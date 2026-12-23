# Historical experiments

Four training runs completed on a single RTX 4090 (24 GB). They started from Qwen2.5-Math-1.5B or its SFT-derived model and used BF16. The values below were recorded during training.

## Evaluation

| Run | Dataset | Optimization steps | Starting strict accuracy | Peak strict accuracy (step) | Last evaluation (step) | SwanLab |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| SFT | GSM8K | 256 | 17.44% | 74.83% (256) | 74.83% (256) | [k4mf3ion](https://swanlab.cn/@saveTheAshore/cs336-sft-gsm8k-raw/runs/k4mf3ion) |
| EI | GSM8K | 850 | 73.39% | 77.10% (832, 848) | 76.95% (850) | [5eo31yds](https://swanlab.cn/@saveTheAshore/cs336-ei-gsm8k/runs/5eo31yds) |
| GRPO | GSM8K | 100 | 75.06% | 80.74% (96) | 80.74% (96) | [dfcqje9k](https://swanlab.cn/@saveTheAshore/cs336-grpo-gsm8k/runs/dfcqje9k) |
| GRPO | Math12K | 100 | 42.60% | 54.20% (88) | 50.60% (96) | [y59hymbz](https://swanlab.cn/@saveTheAshore/cs336-grpo-math12k/runs/y59hymbz) |

The [historical evaluation CSV](metrics/historical_eval.csv) contains all 118 logged step-level evaluations, extracted from the original training logs.

GSM8K used 1,319 test questions and Math12K used 500. Evaluations used the R1-Zero prompt, greedy generation with a maximum of 1,024 new tokens and the `</answer>` stop sequence. Strict accuracy measures responses that satisfy the expected output formatting and match the gold answer.

Both GRPO runs saved final checkpoints at step 100, with their last logged evaluation at step 96. Since periodic evaluation used the test splits, the reported peaks are exploratory results. A fresh validation-based selection protocol and final held-out evaluation are needed for a controlled comparison.

## Training configuration

Original environment: Ubuntu 22.04.3 LTS, Python 3.12.16, PyTorch 2.10.0+cu129, Transformers 5.7.0, vLLM 0.19.1, SwanLab 0.10.7 and math-verify 0.7.0.

| Parameter | SFT | EI | GRPO (both datasets) |
| --- | ---: | ---: | ---: |
| Learning rate | 2e-5 | 1e-5 | 1e-5 |
| Train batch size | 64 | 16 | 256 |
| Micro-batch size | 2 | 1 | 1 |
| Gradient accumulation | 32 | 16 | 256 |
| Training budget | 256 steps | 5 rounds | 100 steps |
| Prompts per rollout batch | — | 512 | 32 |
| Responses per prompt | — | 8 | 8 |
| Rollout temperature | — | 1.0 | 1.0 |
| Rollouts generated | — | 20,480 | 25,600 per run |
| Evaluation interval | 8 steps | 16 steps + round end | 8 steps |

All runs used seed 42 and vLLM with GPU memory utilization of 0.2. SFT used all 7,473 GSM8K training questions converted to reasoning traces. EI and GRPO initialized from the final SFT model. GRPO used group-mean reward centering, disabled group standard-deviation normalization, clipping range 0.2, mask-mean normalization and a maximum training sequence length of 2,048 tokens.

### Expert Iteration acceptance rates

| Round | Generated | Accepted | Acceptance | Round-end strict accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4,096 | 2,428 | 59.28% | 74.45% |
| 2 | 4,096 | 2,658 | 64.89% | 75.82% |
| 3 | 4,096 | 2,738 | 66.85% | 75.66% |
| 4 | 4,096 | 2,778 | 67.82% | 76.12% |
| 5 | 4,096 | 3,032 | 74.02% | 76.95% |
| Total | 20,480 | 13,634 | 66.57% | — |

## Verification and limitations

- The tiny-model checkpoint smoke test passed for the SFT, EI and GRPO checkpoint layouts on both CPU and an NVIDIA A30. Restored random-number streams, next-step loss and model parameters matched continuous training exactly.
- Historical training weights and optimizer files are unavailable. The run records preserve step counts and evaluation metrics; the provided code and launcher configurations support new training.
- The original training logs contain vLLM weight-reload warnings. Their impact has yet to be established through a dedicated post-update generation test and re-evaluation of saved model weights.

The [checkpoint smoke test](scripts/smoke_checkpoint.py) also passed on CPU in this published source snapshot.
