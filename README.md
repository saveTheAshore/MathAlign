# MathAlign

**单卡大语言模型数学推理能力后训练项目**

MathAlign 以 Qwen2.5-Math-1.5B 为基础模型，探索监督微调（SFT）、专家迭代（Expert Iteration，EI）和组相对策略优化（GRPO）对模型数学推理能力的提升。项目使用 PyTorch 实现训练目标、采样与策略更新流程，结合 vLLM 加速生成、SwanLab 记录实验，并支持断点续训。

## 实验结果

### GSM8K 独立验证协议

在单张 NVIDIA A30（24 GB）上重新训练，GSM8K 训练集按 seed 42 划分为 6,723 道训练题和 750 道验证题。训练期间仅用 validation 选择 checkpoint，官方 1,319 道 test 题用于最终评测。表中准确率均为严格准确率，要求输出格式符合规范且最终答案正确。

| 模型 | Validation 严格准确率（750 题） | Test 严格准确率（1,319 题） |
|---|---:|---:|
| GSM8K SFT step 256 | 79.33% | 73.39% |
| GSM8K SFT step 512 | 78.53% | 73.01% |
| GSM8K GRPO step 150 | 83.87% | 78.01% |
| GSM8K GRPO step 200 | **85.87%** | **77.56%** |
| 历史 GSM8K EI step 850 | — | 76.95% |

GRPO 从 SFT step 256 初始化，step 200 在 test 上净增 **55 道正确题（+4.17 个百分点）**。该 checkpoint 在 GRPO 训练期间的 validation 得分最高。SFT 的 validation 峰值出现在 step 192（80.67%），延长至 512 步后 test 得分较 step 256 低 0.38 个百分点。SVAMP 独立评测、训练曲线与错误分析见 [GSM8K 实验结果与错误分析](docs/gsm8k-results/README.md)。

### 历史基准实验

历史实验在单张 NVIDIA RTX 4090（24 GB）上完成，采用 BF16 全参数训练。

| 训练路径 | 评测数据集 | 初始准确率 | 最佳准确率 | 训练耗时 |
| --- | --- | ---: | ---: | ---: |
| Base → SFT | GSM8K | 17.44% | **74.83%** | 37 分钟 |
| SFT → EI | GSM8K | 73.39% | **77.10%** | 约 74 分钟 |
| SFT → GRPO | GSM8K | 75.06% | **80.74%** | 110 分钟 |
| SFT → GRPO | Math12K | 42.60% | **54.20%** | 142 分钟 |

历史实验在训练期间周期性评测基准测试集，最佳准确率为训练过程中的记录峰值；历史权重已缺失，无法独立复评。详细配置、checkpoint 核查和限制见 [EXPERIMENTS.md](EXPERIMENTS.md)，逐步评测数据见 [metrics/historical_eval.csv](metrics/historical_eval.csv)。

## 核心实现

- **监督微调（SFT）**：实现仅针对 response token 的下一词元预测损失、响应掩码和梯度累积。
- **专家迭代（EI）**：对每道数学题采样多条推理轨迹，根据答案正确性筛选高质量样本，迭代更新模型。
- **组相对策略优化（GRPO）**：实现组内相对优势计算、token 级重要性采样比率、裁剪策略梯度损失与响应长度归一化。
- **生成与评测**：利用 vLLM 批量生成 rollout，支持策略权重重载、数学答案验证以及零样本和三样本提示词评测。
- **断点续训**：保存模型、分词器、优化器、随机数生成器状态及训练进度，通过完成标记自动恢复最新的完整 checkpoint。

## 项目结构

| 路径 | 功能 |
| --- | --- |
| [`mathalign/train_sft_step.py`](mathalign/train_sft_step.py)、[`mathalign/sft_utils.py`](mathalign/sft_utils.py) | SFT 训练、分词、响应掩码与监督损失 |
| [`mathalign/train_ei_step.py`](mathalign/train_ei_step.py) | 专家迭代训练流程 |
| [`mathalign/train_grpo.py`](mathalign/train_grpo.py)、[`mathalign/grpo_utils.py`](mathalign/grpo_utils.py) | GRPO 训练、组内奖励处理与策略梯度损失 |
| [`mathalign/drgrpo_grader.py`](mathalign/drgrpo_grader.py)、[`mathalign/prompts/`](mathalign/prompts/) | 数学答案验证、格式奖励与提示词 |
| [`mathalign/checkpointing.py`](mathalign/checkpointing.py) | checkpoint 保存与恢复 |
| [`mathalign/run_*.sh`](mathalign/) | 历史实验启动脚本，支持环境变量覆盖配置 |
| [`scripts/`](scripts/) | 数据划分、checkpoint 评测与 smoke test |
| [`docs/gsm8k-results/`](docs/gsm8k-results/README.md) | GSM8K / SVAMP 成绩、训练曲线与错误分析 |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | 实验配置、核查记录与限制 |

## 快速开始

### 环境

从仓库根目录在同一个 Bash 会话中执行下列命令。实测环境为 Ubuntu 22.04、Python 3.12、PyTorch 2.10.0+cu129、Transformers 5.7.0 和 vLLM 0.19.1，单张 NVIDIA A30 24 GB。训练策略模型使用 PyTorch SDPA，GPU 安装可跳过独立的 `flash-attn` 包。仅进行本地 CPU 验证时，执行 `uv sync --locked` 即可安装所需依赖。

```bash
UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --locked --extra gpu --no-install-package flash-attn

base_model="$PWD/models/Qwen2.5-Math-1.5B"
gpu_python() {
  env -u LD_LIBRARY_PATH -u LIBRARY_PATH \
    CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    .venv-gpu/bin/python "$@"
}
```

清理 CUDA 环境变量可解决实测主机上系统 CUDA 12.4 与 PyTorch CUDA 12.9 动态库的冲突。SwanLab 使用 `local` 模式，指标写入 `swanlog/`；图形仪表板需安装 `swanlab[dashboard]`。单个完整 checkpoint 约占 8.6 GiB，训练中同步评测权重还会临时写入约 2.9 GiB。

### 准备模型与数据

下载基础模型及公开数据集，或手动将完整模型和 tokenizer 文件放到 `models/Qwen2.5-Math-1.5B/`（[Qwen2.5-Math-1.5B](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B)）。

```bash
uv run --extra gpu hf download Qwen/Qwen2.5-Math-1.5B \
  --local-dir models/Qwen2.5-Math-1.5B

mkdir -p data/gsm8k data/math12k
for split in train test; do
  curl -fL "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/${split}.jsonl" \
    -o "data/gsm8k/${split}.jsonl"
done
uv run --extra gpu hf download hiyouga/math12k --repo-type dataset \
  --include 'data/*.parquet' --local-dir data/math12k
```

GSM8K 原始训练集按 seed 42 划为 6,723 道训练题和 750 道验证题。GRPO 和 EI 使用原始问答样式的训练子集，SFT 复用相同题目并转换为带标签的 prompt 和 response。

```bash
gpu_python scripts/prepare_gsm8k_split.py --seed 42 --validation-size 750

gpu_python - <<'PY'
import json
from pathlib import Path
from mathalign.convert_gsm8k import process_line

data_dir = Path("data/gsm8k")
with (data_dir / "train_split.jsonl").open(encoding="utf-8") as source:
    with (data_dir / "train_sft_reason_gsm8k_split.jsonl").open("w", encoding="utf-8") as output:
        for line in source:
            example = process_line(line)
            if example is not None:
                output.write(json.dumps(example, ensure_ascii=False) + "\n")
PY
```

### 训练与评测

以下命令复现 512 步 SFT 与 200 步 GRPO 的独立验证实验。

```bash
gpu_python scripts/smoke_checkpoint.py --device cuda:0
gpu_python scripts/smoke_vllm.py --model "$base_model"

sft_dir="$PWD/results/repro-sft-gsm8k"
grpo_dir="$PWD/results/repro-grpo-gsm8k"

gpu_python -u mathalign/train_sft_step.py \
  --model_id "$base_model" --output_dir "$sft_dir" \
  --train_data_path data/gsm8k/train_sft_reason_gsm8k_split.jsonl \
  --val_data_path data/gsm8k/validation.jsonl \
  --max_steps 512 --lr 2e-5 --seed 42 --batch_size 64 \
  --micro_batch_size 2 --gradient_accumulation_steps 32 \
  --max_tokens 1024 --vllm_gpu_util 0.2 \
  --eval_every_steps 32 --save_every_steps 64 --max_eval_samples 750 \
  --swanlab_mode local

# 为 vLLM 和 Transformers 提供一个同时包含权重和 tokenizer 的初始化目录。
init_dir="$grpo_dir/init"
mkdir -p "$init_dir"
for file in "$sft_dir"/checkpoint256/{model,tokenizer}/*; do
  ln -sfn "$file" "$init_dir/"
done

PYTORCH_ALLOC_CONF=expandable_segments:True \
gpu_python -u mathalign/train_grpo.py \
  --model_id "$init_dir" --output_dir "$grpo_dir" \
  --train_data_path data/gsm8k/train_split.jsonl \
  --test_data_path data/gsm8k/validation.jsonl \
  --n_grpo_steps 200 --lr 1e-5 --seed 42 \
  --rollout_batch_size 256 --group_size 8 --train_batch_size 256 \
  --gradient_accumulation_steps 256 --sampling_max_tokens 1024 --vllm_gpu_util 0.2 \
  --eval_every_steps 10 --max_eval_samples 750 --save_every_steps 50 \
  --keep_last_n_checkpoints 2 --swanlab_mode local
```

GRPO 的 `--test_data_path` 参数在训练脚本里指定周期评测输入，上面使用 validation 文件。中断后可用原命令加 `--resume auto`，从相同输出目录下最近一个带 `COMPLETE` 标记的 checkpoint 续训。`--keep_last_n_checkpoints 2` 只保留最近两个完整 checkpoint；设为 `0` 会保留全部。

使用本轮划分重跑 EI 时，可复用上面的 `init_dir`：

```bash
gpu_python -u mathalign/train_ei_step.py \
  --model_id "$init_dir" --output_dir "$PWD/results/repro-ei-gsm8k" \
  --train_data_path data/gsm8k/train_split.jsonl --val_data_path data/gsm8k/validation.jsonl \
  --n_ei_steps 5 --ei_batch_size 512 --rollouts 8 --epochs_per_ei 1 \
  --batch_size 16 --micro_batch_size 1 --lr 1e-5 --seed 42 \
  --max_tokens 1024 --vllm_gpu_util 0.2 --eval_every_steps 16 \
  --max_eval_samples 750 --save_every_steps 100 --swanlab_mode local
```

Math12K 使用同一个 GRPO 入口，训练与周期评测路径分别传入 Math12K 的 Parquet 文件，列为 `problem` 和 `answer`。

在训练进程退出后，对 checkpoint 做统一最终评测：

```bash
evaluate_gsm8k() {
  gpu_python scripts/evaluate_gsm8k_checkpoint.py \
    --model "$1" --data data/gsm8k/test.jsonl \
    --output "$PWD/results/repro-gsm8k-test/$2.jsonl" \
    --batch-size 16 --max-tokens 1024 --gpu-memory-utilization 0.85
}

evaluate_gsm8k "$sft_dir/checkpoint256" sft_step256
evaluate_gsm8k "$sft_dir/sft_steps512_subsetNone_filteredFalse" sft_step512
evaluate_gsm8k "$grpo_dir/grpo_step150" grpo_step150
evaluate_gsm8k "$grpo_dir/grpo_step200" grpo_step200
```

评测入口支持包含 `model/` 和 `tokenizer/` 的完整 checkpoint 目录，也支持 SFT 最终导出的模型目录。每个 checkpoint 使用相同的 R1 prompt、greedy 解码、最多 1,024 个生成 token，遇到 `</answer>` 时停止并保留该标签。JSONL 保存逐题回答和 token IDs，配套 `.summary.json` 包含准确率、平均生成 token 数和截断率。

### 历史实验启动脚本

`mathalign/run_*.sh` 保留历史实验的超参数。各脚本支持通过环境变量自定义 `MODEL_ID`、训练集及评测集路径和 `OUTPUT_BASE`；设置 `RESUME_ARG="--resume auto"` 可恢复中断的训练。

```bash
export SWANLAB_MODE=local
bash mathalign/run_sft_step.sh
bash mathalign/run_ei_step.sh
bash mathalign/run_grpo_step.sh
bash mathalign/run_grpo_math12k.sh
```

其他验证命令：

```bash
# 小规模提示词评测
gpu_python scripts/evaluate_gsm8k_prompts.py \
  --model models/Qwen2.5-Math-1.5B --limit 16

# 在 CPU 上验证 checkpoint 保存与恢复（GPU 可使用 --device cuda:0）
uv run python scripts/smoke_checkpoint.py --device cpu
```

## 实验局限

- 当前 GSM8K 重训使用单个 seed。GRPO step 200 的 validation 与 test 准确率相差 8.31 个百分点，test 上 step 150 多答对 6 题。模型选择按 validation 口径报告。
- 历史 EI 和 Math12K 实验在训练期间反复使用 test，旧权重已缺失。新 GSM8K GRPO 曾保存 step 100，之后由 checkpoint 保留策略清理。这些阶段的可比证据来自归档日志和指标，具体见 [EXPERIMENTS.md](EXPERIMENTS.md)。
- 严格评分要求答案格式合规，无法衡量完整推理过程的质量。逐题分析记录了题意遗漏、百分比基数错误和长输出截断，见 [典型错误](docs/gsm8k-results/README.md#典型错误)。

## 致谢

本项目基于斯坦福大学 [Language Modeling from Scratch](https://stanford-cs336.github.io/spring2026/) 课程第五次作业开展数学推理对齐实验，课程基础代码与提示词保留原始署名。数学答案评测器改编自 [Understand R1-Zero](https://github.com/sail-sg/understand-r1-zero)，并保留 Apache 2.0 版权声明及[许可证文本](licenses/Apache-2.0.txt)。

基础模型及数据集来源：[Qwen2.5-Math-1.5B](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B)、[GSM8K](https://github.com/openai/grade-school-math)、[Math12K](https://huggingface.co/datasets/hiyouga/math12k)。
