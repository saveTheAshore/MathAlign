# MathAlign

**LLM post-training for mathematical reasoning on a single GPU**

MathAlign explores how supervised fine-tuning (SFT), Expert Iteration (EI), and Group Relative Policy Optimization (GRPO) improve Qwen2.5-Math-1.5B on mathematical reasoning tasks. The project implements the training objectives and rollout-to-update loop in PyTorch, uses vLLM for generation and SwanLab for experiment tracking, and supports resumable training.

## Results

Historical experiments ran on one NVIDIA RTX 4090 (24 GB), using BF16 full-parameter training.

| Training path | Benchmark | Start | Best recorded | Training time |
| --- | --- | ---: | ---: | ---: |
| Base → SFT | GSM8K | 17.44% | **74.83%** | 37 min |
| SFT → Expert Iteration | GSM8K | 73.39% | **77.10%** | ~74 min |
| SFT → GRPO | GSM8K | 75.06% | **80.74%** | 110 min |
| SFT → GRPO | Math12K | 42.60% | **54.20%** | 142 min |

Strict accuracy requires a correctly formatted answer and a correct final result. Each row has its own initial evaluation. The four runs took approximately six GPU-hours in total. These are historical peak measurements from periodic evaluations on the benchmark test splits. Historical model weights are unavailable for independent checkpoint evaluation, and vLLM weight-reload warnings remain to be investigated. See [experiment details](EXPERIMENTS.md) and [step-level metrics](metrics/historical_eval.csv) for step numbers, hyperparameters, run records and limitations.

## Implementation

- **SFT:** Response-only next-token loss, masked token probabilities and gradient accumulation.
- **Expert Iteration:** Sample multiple reasoning traces per question, filter by verifiable correctness and fine-tune on accepted traces over successive iterations.
- **GRPO:** Compute group-relative advantages, token-level importance ratios, clipped policy-gradient loss and response-length-aware normalization.
- **Generation and grading:** vLLM rollout generation, policy-weight reloads, mathematical answer validation, and zero-shot / three-shot prompt evaluation.
- **Checkpointing:** Save model, tokenizer, optimizer, random number generator states and training progress, with a completion marker and automatic recovery of the latest complete checkpoint.

## Repository layout

| Path | Purpose |
| --- | --- |
| [`cs336_alignment/train_sft_step.py`](cs336_alignment/train_sft_step.py) | Supervised fine-tuning |
| [`cs336_alignment/train_ei_step.py`](cs336_alignment/train_ei_step.py) | Expert Iteration |
| [`cs336_alignment/train_grpo.py`](cs336_alignment/train_grpo.py) | GRPO training |
| [`cs336_alignment/grpo_utils.py`](cs336_alignment/grpo_utils.py) | Group-relative rewards and policy-gradient objectives |
| [`cs336_alignment/sft_utils.py`](cs336_alignment/sft_utils.py) | Tokenization, response masking and SFT objectives |
| [`cs336_alignment/checkpointing.py`](cs336_alignment/checkpointing.py) | Checkpoint save and resume |
| [`scripts/`](scripts/) | Prompt evaluation and checkpoint smoke test |

## Getting started

Python 3.12 and [uv](https://docs.astral.sh/uv/) are required. GPU training targets Linux x86-64 with a CUDA-compatible NVIDIA GPU. The locked environment retains the original experiment's package indexes and uses a community FlashAttention wheel for PyTorch 2.10 and CUDA 12.9.

```bash
git clone https://github.com/saveTheAshore/MathAlign.git
cd MathAlign
uv sync --locked --extra gpu --no-install-package flash-attn
uv sync --locked --extra gpu
```

### Prepare the model and data

Download the base model and public benchmark files into the locations expected by the launchers.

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

### Train

The supplied launchers reproduce the historical hyperparameters, including periodic benchmark-test evaluation. For a new comparison, create separate validation splits and pass their paths via `VAL_DATA` or `TEST_DATA`, then reserve the original test splits for final evaluation.

```bash
export SWANLAB_MODE=local

# Generate the SFT initialization checkpoint.
bash cs336_alignment/run_sft_step.sh

# Independent branches initialized from SFT.
bash cs336_alignment/run_ei_step.sh
bash cs336_alignment/run_grpo_step.sh
bash cs336_alignment/run_grpo_math12k.sh
```

Each launcher accepts a custom `MODEL_ID`, training and evaluation data paths and `OUTPUT_BASE` through environment variables. To resume an interrupted run with the same output directory, set `RESUME_ARG="--resume auto"` before invoking its launcher.

### Evaluate and verify checkpoints

```bash
# Small GPU prompt-evaluation run.
uv run --extra gpu python scripts/evaluate_gsm8k_prompts.py \
  --model models/Qwen2.5-Math-1.5B --limit 16

# CPU-only checkpoint round-trip test (also works on CUDA with --device cuda:0).
uv run python scripts/smoke_checkpoint.py --device cpu
```

For CPU-only local verification, `uv sync --locked` suffices.

## Acknowledgments

Built as a mathematical reasoning alignment project based on [Stanford CS336](https://stanford-cs336.github.io/spring2026/) Assignment 5. Course scaffolding and prompts retain their original attribution. The included math grader is adapted from [Understand R1-Zero](https://github.com/sail-sg/understand-r1-zero) and retains its Apache 2.0 notice and [license text](licenses/Apache-2.0.txt).

Model and dataset sources: [Qwen2.5-Math-1.5B](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B), [GSM8K](https://github.com/openai/grade-school-math), [Math12K](https://huggingface.co/datasets/hiyouga/math12k).
