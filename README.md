# MathAlign

**单卡大语言模型数学推理能力后训练项目**

MathAlign 以 Qwen2.5-Math-1.5B 为基础模型，探索监督微调（SFT）、专家迭代（Expert Iteration，EI）和组相对策略优化（GRPO）对模型数学推理能力的提升。项目使用 PyTorch 实现训练目标、采样与策略更新流程，结合 vLLM 加速生成、SwanLab 记录实验，并支持断点续训。

## 实验结果

历史实验均在单张 NVIDIA RTX 4090（24 GB）上进行，采用 BF16 全参数训练。

| 训练路径 | 评测数据集 | 初始准确率 | 最佳准确率 | 训练耗时 |
| --- | --- | ---: | ---: | ---: |
| Base → SFT | GSM8K | 17.44% | **74.83%** | 37 分钟 |
| SFT → EI | GSM8K | 73.39% | **77.10%** | 约 74 分钟 |
| SFT → GRPO | GSM8K | 75.06% | **80.74%** | 110 分钟 |
| SFT → GRPO | Math12K | 42.60% | **54.20%** | 142 分钟 |

准确率采用严格评测标准，要求输出格式符合规范且最终答案正确。各实验分别记录初始准确率，四次训练累计约消耗 6 GPU 小时。表中最佳准确率为历史训练过程中在基准测试集上定期评测得到的峰值。历史模型权重目前无法用于独立复评，vLLM 权重重载警告的影响仍待验证。具体训练步数、超参数、运行记录和实验限制见[实验详情](EXPERIMENTS.md)与[逐步评测数据](metrics/historical_eval.csv)。

## 核心实现

- **监督微调（SFT）**：实现仅针对 response token 的下一词元预测损失、响应掩码和梯度累积。
- **专家迭代（EI）**：对每道数学题采样多条推理轨迹，根据答案正确性筛选高质量样本，迭代更新模型。
- **组相对策略优化（GRPO）**：实现组内相对优势计算、token 级重要性采样比率、裁剪策略梯度损失与响应长度归一化。
- **生成与评测**：利用 vLLM 批量生成 rollout，支持策略权重重载、数学答案验证以及零样本和三样本提示词评测。
- **断点续训**：保存模型、分词器、优化器、随机数生成器状态及训练进度，通过完成标记自动恢复最新的完整 checkpoint。

## 项目结构

| 文件 | 功能 |
| --- | --- |
| [`cs336_alignment/train_sft_step.py`](cs336_alignment/train_sft_step.py) | SFT 训练流程 |
| [`cs336_alignment/train_ei_step.py`](cs336_alignment/train_ei_step.py) | 专家迭代训练流程 |
| [`cs336_alignment/train_grpo.py`](cs336_alignment/train_grpo.py) | GRPO 训练流程 |
| [`cs336_alignment/grpo_utils.py`](cs336_alignment/grpo_utils.py) | 组内奖励处理与策略梯度损失 |
| [`cs336_alignment/sft_utils.py`](cs336_alignment/sft_utils.py) | 分词、响应掩码与 SFT 损失 |
| [`cs336_alignment/checkpointing.py`](cs336_alignment/checkpointing.py) | checkpoint 保存与恢复 |
| [`scripts/`](scripts/) | 提示词评测与 checkpoint 验证脚本 |

## 快速开始

项目使用 Python 3.12 和 [uv](https://docs.astral.sh/uv/) 管理依赖。GPU 训练环境为 Linux x86-64，需要支持 CUDA 的 NVIDIA 显卡。依赖锁定文件保留了原实验使用的软件包镜像，并使用适配 PyTorch 2.10 与 CUDA 12.9 的社区 FlashAttention wheel。

```bash
git clone https://github.com/saveTheAshore/MathAlign.git
cd MathAlign
uv sync --locked --extra gpu --no-install-package flash-attn
uv sync --locked --extra gpu
```

### 准备模型与数据

下载基础模型及公开数据集至训练脚本所使用的目录。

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

(cd cs336_alignment && uv run --extra gpu python convert_gsm8k.py)
```

### 模型训练

以下训练脚本采用历史实验的超参数，并在训练期间定期评测基准测试集。如果需要开展新的对比实验，可划分独立验证集，通过 `VAL_DATA` 或 `TEST_DATA` 指定其路径，同时保留原始测试集用于最终评测。

```bash
export SWANLAB_MODE=local

# 首先进行 SFT，获得后续训练的初始化模型
bash cs336_alignment/run_sft_step.sh

# 从 SFT 模型出发，分别进行 EI 和 GRPO 训练
bash cs336_alignment/run_ei_step.sh
bash cs336_alignment/run_grpo_step.sh
bash cs336_alignment/run_grpo_math12k.sh
```

各训练脚本均支持通过环境变量自定义 `MODEL_ID`、训练集及评测集路径和 `OUTPUT_BASE`。如需恢复中断的训练，可在使用相同输出目录的前提下，运行脚本前设置 `RESUME_ARG="--resume auto"`。

### 模型评测与断点恢复验证

```bash
# 在 GPU 上进行小规模提示词评测
uv run --extra gpu python scripts/evaluate_gsm8k_prompts.py \
  --model models/Qwen2.5-Math-1.5B --limit 16

# 在 CPU 上验证 checkpoint 保存与恢复（GPU 可使用 --device cuda:0）
uv run python scripts/smoke_checkpoint.py --device cpu
```

仅进行本地 CPU 验证时，执行 `uv sync --locked` 即可安装所需依赖。

## 致谢

本项目基于 [Stanford CS336](https://stanford-cs336.github.io/spring2026/) Assignment 5 开展数学推理对齐实验，课程基础代码与提示词保留原始署名。数学答案评测器改编自 [Understand R1-Zero](https://github.com/sail-sg/understand-r1-zero)，并保留 Apache 2.0 版权声明及[许可证文本](licenses/Apache-2.0.txt)。

基础模型及数据集来源：[Qwen2.5-Math-1.5B](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B)、[GSM8K](https://github.com/openai/grade-school-math)、[Math12K](https://huggingface.co/datasets/hiyouga/math12k)。
