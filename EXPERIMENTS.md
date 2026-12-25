# 历史实验清单与 checkpoint 核查（M0）

## 1. 实验结果

四次成功的训练均于 2026-12-15 在单张 NVIDIA GeForce RTX 4090 24 GB 上运行，初始模型为 Qwen2.5-Math-1.5B。

| 实验 | 训练规模 | 初始 Strict Acc. | 最佳已记录 Strict Acc. | 最后评测 Strict Acc. | 训练耗时 | SwanLab run ID |
|---|---|---:|---:|---:|---|---|
| Base → SFT（GSM8K） | 256 steps，7,473 条训练样本 | 17.44% | 74.83%（256） | 74.83%（256） | 36m 37s | [k4mf3ion](https://swanlab.cn/@saveTheAshore/cs336-sft-gsm8k-raw/runs/k4mf3ion) |
| SFT → EI（GSM8K） | 5 轮，850 optimizer steps，20,480 rollouts | 73.39% | 77.10%（832、848） | 76.95%（850） | 约 1h 14m | [5eo31yds](https://swanlab.cn/@saveTheAshore/cs336-ei-gsm8k/runs/5eo31yds) |
| SFT → GRPO（GSM8K） | 100 steps，25,600 rollouts | 75.06% | 80.74%（96） | 80.74%（96） | 1h 50m 22s | [dfcqje9k](https://swanlab.cn/@saveTheAshore/cs336-grpo-gsm8k/runs/dfcqje9k) |
| SFT → GRPO（Math12K） | 100 steps，25,600 rollouts | 42.60% | 54.20%（88） | 50.60%（96） | 2h 21m 54s | [y59hymbz](https://swanlab.cn/@saveTheAshore/cs336-grpo-math12k/runs/y59hymbz) |

历史四次实验的逐步评测记录保存在 [metrics/historical_eval.csv](metrics/historical_eval.csv)。

SFT、GRPO 耗时取自日志末尾训练进度条，EI 耗时来自 vLLM 初始化到关闭的日志时间（15:33:13 至 16:47:10）；四次合计约 6 GPU hours，为历史记录口径下的估计。

历史评测使用 GSM8K test（1,319 题）或 Math12K test（500 题），且训练中反复评测过。两项 GRPO 在 step 100 保存模型，但最近一次评测均为 step 96，因此最后一列准确率须结合所标注步数使用。新实验使用独立 validation 选取 checkpoint。

### EI 每轮数据筛选结果

| 轮次 | 生成轨迹 | 正确专家样本 | 采样成功率 | 轮末全局步数 | 轮末 Strict Acc. |
|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 2,428 | 59.28% | 151 | 74.45% |
| 2 | 4,096 | 2,658 | 64.89% | 317 | 75.82% |
| 3 | 4,096 | 2,738 | 66.85% | 488 | 75.66% |
| 4 | 4,096 | 2,778 | 67.82% | 661 | 76.12% |
| 5 | 4,096 | 3,032 | 74.02% | 850 | 76.95% |
| 合计 | 20,480 | 13,634 | 66.57% | 850 | 76.95% |

## 2. 历史训练配置

共同环境为 Ubuntu 22.04.3 LTS、Python 3.12.16、PyTorch 2.10.0+cu129、Transformers 5.7.0、vLLM 0.19.1、SwanLab 0.10.7、math-verify 0.7.0。所有实验 seed 为 42，使用 BF16、`r1_zero.prompt` 和同一 GPU 上的 vLLM（`gpu_memory_utilization=0.2`）。历史评测为 greedy 生成（temperature 0，最大生成长度 1,024 tokens，遇到 `</answer>` 停止并保留停止字符串）。

| 配置项 | SFT | EI | GRPO（两个数据集相同） |
|---|---:|---:|---:|
| 学习率 | 2e-5 | 1e-5 | 1e-5 |
| Batch size | 64 | 16 | 256 |
| Micro batch size | 2 | 1 | 1 |
| Gradient accumulation | 32 | 16 | 256 |
| 训练步数或迭代轮数 | 256 steps | 5 轮，850 steps | 100 steps |
| 每轮采样题目 | — | 512 | 32（每 step） |
| 每题 rollout 数 | — | 8 | 8 |
| Rollout temperature | — | 1.0 | 1.0 |
| 每批 rollout 训练 epochs | — | 1 | 1 |
| 最长生成长度（tokens） | 1,024（评测） | 1,024 | 1,024 |
| 周期评测间隔 | 8 steps | 16 steps、每轮结束 | 8 steps |
| 周期 checkpoint 间隔 | 100 steps、训练结束 | 100 steps、每轮结束 | 100 steps、训练结束 |

- SFT 使用 `data/gsm8k/train_sft_reason_gsm8k_raw.jsonl` 全部 7,473 条样本，未开启 `filter_correct`。
- EI 和 GSM8K GRPO 使用 `data/gsm8k/train.jsonl`；Math12K GRPO 使用 `data/math12k/data/train-00000-of-00001.parquet`，原始 12,000 条，日志记录有效训练题目 11,998 条。
- 两次 GRPO 使用 `grpo_clip`、clip range 0.2、`mask_mean`、`advantage_eps=1e-6`，关闭组内 reward 标准差归一化，训练最大长度为 2,048 tokens。采样 batch 256 除以 group size 8 得到每 step 32 道次题目；100 steps 共 3,200 道次题目，可重复采样。
- EI、GRPO 的初始化模型都是历史 SFT step 256 的最终保存目录。

## 3. Checkpoint 核查

原 GPU 主机工作目录为 `/root/cs336-alignment`，用户已确认原主机释放。以下是原训练目录相对于项目根目录的路径。

| 实验 | 最终 checkpoint 路径 | 本地训练进度 | 本地权重与续训状态 |
|---|---|---|---|
| SFT | `results/sft-gsm8k-raw-fixed/sft_size7473_steps256_gsm8k_raw_fixed/checkpoint256` | `next_step=256` | 缺失 |
| EI | `results/ei-gsm8k-from-sft/ei_from_sft_steps256_ei5_Db512_G8_ep1/checkpoint850` | `next_ei_step=5`, `global_step=850` | 缺失 |
| GSM8K GRPO | `results/grpo-gsm8k-from-sft/grpo_from_sft_steps256_g100_rb256_gs8/grpo_step100` | `next_step=100`, `global_step=100` | 缺失 |
| Math12K GRPO | `results/grpo-math12k-from-sft/grpo_math12k_from_sft_steps256_g100_rb256_gs8/grpo_step100` | `next_step=100`, `global_step=100` | 缺失 |

历史 SFT 用于初始化后续训练的最终模型目录为 `results/sft-gsm8k-raw-fixed/sft_size7473_steps256_gsm8k_raw_fixed/sft_steps256_subset7473_filteredFalse`，当前本地该目录为空。

另外，本地保留了 SFT step 100、step 200 和 EI step 800 的 `training_state.json`。EI step 800 中包含第五轮 3,032 条专家样本，训练进度为 `next_ei_step=4`、`inner_step=139`、`global_step=800`。

在项目及相邻 assignment5 副本内核查后，共找到上述七份历史 `training_state.json`。这些 checkpoint 均缺少 `COMPLETE`、模型文件、tokenizer 文件、`optimizer.pt`、`rng_state.pt`，不满足 `mathalign/checkpointing.py` 的完整性条件，也没有找到其他历史模型权重备份。当前无法从历史 SFT/EI/GRPO checkpoint 进行精确续训。

本地 `models/Qwen2.5-Math-1.5B/` 仍有原始模型、tokenizer 和 3,087,467,144 字节的 `model.safetensors`，可作为重新训练的起点。

## 4. 验证结果与最小重训范围

| 验证项目 | 结果 | 说明 |
|---|---|---|
| Qwen2.5-Math-1.5B 本地权重加载 | 通过（CPU） | 离线 BF16 加载，模型参数量 1,543,714,304 |
| Qwen2.5-Math-1.5B 推理 | 通过（CPU） | 使用原 R1 prompt greedy 生成 8 tokens；`2 plus 2 is 4</` |
| Checkpoint 保存、定位与恢复 | 通过（CPU） | Tiny GPT-2、AdamW，分别验证 SFT、EI、GRPO 的 checkpoint 前缀和进度字段 |
| 恢复模型、tokenizer、optimizer、RNG | 通过（CPU） | 恢复 Python、NumPy 和 Torch RNG 后，继续训练一步，loss 1.788722038269043 与连续训练逐位一致，所有模型参数逐位一致 |
| 历史训练权重的加载、推理与 optimizer 恢复 | 无法验证 | 原 GPU 主机已释放，本地仅有训练进度 JSON，无历史模型和 optimizer 权重 |
| CUDA 断点恢复 | 通过（NVIDIA A30 24 GB） | 2026-12-23 在新主机用 `.venv-gpu` 的 PyTorch 2.10.0+cu129 执行 `scripts/smoke_checkpoint.py --device cuda:0`，SFT、EI、GRPO 三个恢复用例全部通过，恢复后 loss 为 1.7965255975723267，模型参数、optimizer 和 Python/NumPy/Torch RNG 均与连续训练一致 |
| GPU/vLLM 实际模型推理及权重同步 | 通过（NVIDIA A30 24 GB） | 2026-12-23 上传并校验完整 Base 权重后，Transformers BF16 CUDA 生成和 vLLM Base 生成均得到 `2 plus 2 is 4</`。修改 smoke test 使用 PyTorch SDPA 以适配未安装独立 `flash-attn` 的环境。策略权重同步后，vLLM 首 token 从 17 变为 1000，与策略模型预期一致，`Weight reload PASS`。vLLM 重载仍打印 `Failed to load weights` 警告，但本次可控 token 变更验证表明同步结果正确 |

可复验的 checkpoint smoke test 已保存在 [`scripts/smoke_checkpoint.py`](scripts/smoke_checkpoint.py)。本地执行 `python scripts/smoke_checkpoint.py --device cpu`、新 GPU 主机执行 `python scripts/smoke_checkpoint.py --device cuda:0` 均已通过三个恢复用例。该脚本使用临时目录，不改写历史实验产物。

四次成功日志均存在 vLLM 权重重载过程中 `Failed to load weights` 的警告，训练仍正常结束。该警告的实际影响尚未核实，后续 GPU smoke test 应验证 policy 更新前后 vLLM 权重同步及推理输出，统一评测结果需以重新加载实际 checkpoint 后的结果为准。

最小重训范围为重新划分 GSM8K train/validation 后，从本地 Base 重新训练 SFT，再训练 GSM8K GRPO。SFT 训练至累计 512 steps（保存 step 256 作为共同初始化候选），GRPO 至累计 200 steps，按历史训练速度估算约需 5 GPU hours，额外计入加载、验证和调试时间。EI 和 Math12K GRPO 的历史曲线保留；若后续需要对这些最终模型做统一评测，则须从重训后的 SFT checkpoint 重新执行对应训练。当前不将这两项重训纳入核心预算。

新 GPU 主机第一次使用时，先验证 BF16 模型加载、短推理、vLLM 权重同步以及小规模训练 checkpoint 保存与恢复，再启动正式重训。

### M1 正确性与评测准备（2026-12-23）

- 运行环境没有安装独立 `flash-attn`，SFT、EI、GRPO 的 Transformers 加载已统一使用 PyTorch `sdpa`，避免训练入口在新 GPU 主机上启动即失败。
- `scripts/prepare_gsm8k_split.py` 使用 seed 42 将 GSM8K train 的 7,473 条样本固定划分为 6,723 条 train 和 750 条 validation，生成 `data/gsm8k/train_split.jsonl` 与 `data/gsm8k/validation.jsonl`。SFT、EI、GRPO 默认 validation 路径已切换到该独立划分，test 集保留为最终评测集。
- 已执行 GRPO 的 advantage 标准化、PPO/GRPO clipping、masked loss 聚合和空 response mask smoke checks，结果通过。此前已执行 SFT、EI、GRPO CUDA checkpoint 恢复检查，结果通过。
- `scripts/evaluate_gsm8k_prompts.py` 现在逐题保存 `strict_accuracy`、`answer_accuracy`、`format_accuracy`、`generated_tokens` 和 `truncated`，汇总模式同步输出严格准确率、平均生成 token 数和截断率。
- 历史 GRPO step 100 只有训练进度 JSON，没有模型权重，无法按统一配置补评测。Base GPU/vLLM 直接 smoke test 与权重同步已通过。评测脚本的指标字段已通过静态检查，但 API-server 包装器在服务器无外网环境中启动 2 题评测时未完成，未伪造逐题结果。历史 GRPO 结果暂不填入新的独立 validation 表，避免把历史 test 评测误标为独立 validation 结果。

### GSM8K 重训阶段结果（2026-12-24）

| 阶段 | GPU 训练耗时 | Validation Strict Accuracy | 完整 checkpoint |
|---|---:|---:|---|
| Base → SFT 512 steps | 约 1 小时 17 分（循环） | step 0 20.27%，step 192 80.67%，step 512 78.53% | 远端 `results/sft-gsm8k-holdout-512-20261224-091947/` 中每 64 步保存一次 |
| SFT step 256 → GSM8K GRPO 200 steps | 约 4 小时 55 分（含启动） | 初始 79.07%，step 190 85.60%，step 200 85.87% | 远端 `results/grpo-gsm8k-holdout-200-20261224-105047/` 保留 step 150、200 |
| SFT step 256 → GSM8K EI 5 轮 | 约 1 小时 33 分（含启动） | 初始 79.07%，轮末依次为 80.40%、81.07%、82.67%、83.33%、82.27% | 远端 `results/ei-gsm8k-holdout-5rounds-20261224-211557/` 保留第 4 轮最佳验证权重和第 5 轮末 checkpoint |

SFT 和 GRPO 的训练 loss、GRPO 的 rollout reward 以及按字符计的 validation 生成长度保存在服务器 SwanLab 运行目录。两项训练均使用 seed 42、固定的 750 条 GSM8K validation 和 `r1_zero.prompt`。完整曲线和逐题分析见 [GSM8K 实验结果与错误分析](docs/gsm8k-results/README.md)。

EI 与 GRPO 以同一 SFT step 256 初始化，使用相同的 6,723 道训练题、750 道 validation 和 seed 42。EI 每轮抽取 512 道题，每题生成 8 条轨迹，共生成 20,480 条，筛得 13,460 条专家样本，完成 838 次 optimizer 更新。各轮专家样本数为 2,301、2,591、2,714、2,898、2,956。按轮末 validation 严格准确率选择第 4 轮的 step 654。GRPO step 200 累计生成 51,200 条轨迹，同一次更新内的 batch size 与 EI 不同。

### 统一 GSM8K test 评测（2026-12-24）

以下五个当前可用 checkpoint 在 GSM8K test 的 1,319 题上以同一 `r1_zero.prompt`、greedy 解码、最多 1,024 tokens 和 `r1_zero_reward_fn` 评分。SFT 和 GRPO 的逐题预测及完整 token IDs 保存在服务器 `/root/assignment5-alignment/results/m2-3-test/`，EI 的结果保存在该次运行的 `eval/`。

| Checkpoint | Strict Accuracy | Answer Accuracy | Format Accuracy | 平均生成 tokens | 截断率 |
|---|---:|---:|---:|---:|---:|
| EI step 850（历史 run） | 76.95% | 76.95% | 99.85% | — | — |
| SFT step 256 | 73.39% | 73.39% | 99.47% | 99.5 | 0.53% |
| SFT step 512 | 73.01% | 73.01% | 99.77% | 98.6 | 0.23% |
| EI 第 4 轮（step 654） | 75.21% | 75.21% | 99.62% | 97.1 | 0.38% |
| GRPO step 150 | 78.01% | 78.01% | 99.85% | 106.7 | 0.15% |
| GRPO step 200 | 77.56% | 77.56% | 99.92% | 116.4 | 0.08% |

历史 EI step 850 使用同一 1,319 题 GSM8K test、R1 prompt、greedy 解码和 1,024-token 上限。归档 SwanLab 记录包含完整评测的严格准确率、答案准确率、格式准确率，以及 100 道示例。平均生成长度为 243.7 个字符。token 长度和截断率未留存，EI checkpoint 权重已缺失。 [历史 EI run](https://swanlab.cn/@saveTheAshore/cs336-ei-gsm8k/runs/5eo31yds)

从同一 SFT 初始化后，EI 在 test 多答对 24 题（+1.82 个百分点），GRPO step 200 多答对 55 题（+4.17 个百分点）。逐题配对时，EI 相对 SFT 新答对 89 题，丢掉 65 题。GRPO step 150 在 test 比 step 200 多答对 6 题（+0.45 个百分点），两个 checkpoint 的 validation 严格准确率分别为 83.87% 和 85.87%。按 validation 选择 GRPO step 200。原训练曾保存 GRPO step 100，但 `keep_last_n_checkpoints=2` 在 step 200 后删除了该 checkpoint，因此无法补测新 run 的 step 100。历史 run 的 GRPO step 100 权重也缺失。

### SVAMP 独立评测

使用作者发布的 1,000 道 SVAMP 题，按原顺序将 `Body` 与 `Question` 拼接，并将 `Answer` 转为十进制字符串。源文件 SHA-256 为 `5be77703a6d891ae476d7c082787ad361392aa02453b132516cdd5f4e7934e3e`。将题目规范化后进行完全匹配，并在替换数字后再匹配一次，两种方式均未在 GSM8K 的 train、validation 或 test 中发现重题。 [SVAMP 原始数据](https://raw.githubusercontent.com/arkilpatel/SVAMP/main/SVAMP.json)

各 checkpoint 沿用 GSM8K 的 R1 prompt、greedy 解码、1,024-token 生成上限和同一评分器，评测全部 1,000 题。

| Checkpoint | 严格准确率 | 格式准确率 | 平均生成 token | 截断率 |
|---|---:|---:|---:|---:|
| GSM8K SFT step 256 | 74.70%（747/1,000） | 99.90% | 49.75 | 0.10% |
| GSM8K EI 第 4 轮（step 654） | 75.60%（756/1,000） | 100.00% | 48.26 | 0.00% |
| GSM8K GRPO step 150 | 74.00%（740/1,000） | 99.50% | 60.42 | 0.20% |
| GSM8K GRPO step 200 | 72.90%（729/1,000） | 99.70% | 74.29 | 0.20% |

EI 相对 SFT 新答对 45 题，丢掉 36 题，差值为 +0.90 个百分点。GRPO step 200 相对 SFT 新答对 74 题，丢掉 92 题，差值为 −1.80 个百分点，其中加法题少答对 13 道（138/195 对 151/195）。EI 的逐题预测、模型汇总和两套测试的配对统计在该次运行的 `eval/`。SFT 和 GRPO 的预测、模型汇总与按题型统计在服务器 `/root/assignment5-alignment/results/svamp-gsm8k-transfer/`。

GRPO step 150 比 step 200 多答对 11 题（+1.10 个百分点），其中仅 step 150 答对 69 题，仅 step 200 答对 58 题，均答对 671 题，均答错 202 题。step 150 比 SFT step 256 少答对 7 题。完整配对和题型统计见该目录的 `comparison-with-step150.json`。

### Math12K GRPO 重训至 100 步（2026-12-24）

在 A30 上从本轮 GSM8K SFT step 256 初始化，使用 11,496 道 Math12K 训练题和独立的 500 道验证题。验证严格准确率从 45.00% 升至 step 100 的 51.00%，最高为 step 80 的 53.20%。第 100 步训练更新到达时，训练循环耗时约 3 小时 32 分。完成该步验证并保存完整 checkpoint 后停止。当前成绩来自本轮 validation，历史 Math12K 的 54.20% 来自另一组 test 题。完整 checkpoint 保存在服务器 `results/grpo-math12k-holdout-200-20261224-172052/grpo_step100/`。

### T0.2 新 GPU 主机核查（2026-12-23）

服务器为 Ubuntu 22.04.3、Python 3.12.7、NVIDIA A30 24 GB，驱动 550.127.05，系统 CUDA 12.4。`.venv-gpu` 已安装 PyTorch 2.10.0+cu129、Transformers 5.7.0、vLLM 0.19.1、SwanLab 0.10.7 和 NumPy 2.2.6。清除系统注入的 `LD_LIBRARY_PATH` 与 `LIBRARY_PATH` 后，CUDA 可用，A30 BF16 矩阵计算通过，三个 checkpoint 恢复用例全部通过。默认 shell 环境把 CUDA 12.4 库放在虚拟环境库之前，直接导入 PyTorch 会报 `libcusparse.so.12: undefined symbol: __nvJitLinkGetErrorL`，运行 GPU 实验需使用 `env -u LD_LIBRARY_PATH -u LIBRARY_PATH`。

完整 Base 权重已上传至服务器并校验，远端正式文件大小为 3,087,467,144 字节。Transformers BF16 CUDA 生成、vLLM Base 生成以及策略权重同步均已通过 `scripts/smoke_vllm.py`。服务器未安装独立 `flash-attn`，因此 smoke test 使用 PyTorch `sdpa`，vLLM 自身仍选择可用的 FlashAttention 后端。由于历史 SFT、EI 和 GRPO 权重均缺失，核心重训范围仍为从完整 Base 权重重新训练 GSM8K SFT，再以 SFT checkpoint 训练 GSM8K GRPO。

## 5. 证据索引

详细参数、原运行命令和依赖版本均保存在下列 SwanLab 运行目录的 `files/config.yaml`、`files/swanlab-metadata.json`、`files/requirements.txt` 中。

| 实验 | 原训练日志 | SwanLab 本地记录 |
|---|---|---|
| SFT | `logs/sft_1215_144704.log` | `swanlog/run-20261215_144726-k4mf3ion/` |
| EI | `logs/ei_1215_153255.log` | `swanlog/run-20261215_153309-5eo31yds/` |
| GSM8K GRPO | `logs/grpo_1215_165416.log` | `swanlog/run-20261215_165425-dfcqje9k/` |
| Math12K GRPO | `logs/grpo_math12k_1215_185034.log` | `swanlog/run-20261215_185049-y59hymbz/` |

对应四个最终 checkpoint 的 `training_state.json` 中的 SwanLab run ID 与以上日志和运行配置一致。
