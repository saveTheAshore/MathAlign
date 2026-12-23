import torch
import json
import random
import swanlab
import os
import argparse
import numpy as np
from tqdm import tqdm
from torch.optim import AdamW
from transformers import AutoModelForCausalLM,AutoTokenizer
from vllm import LLM,SamplingParams
from unittest.mock import patch
import tempfile
import shutil

from cs336_alignment.sft_utils import(
    tokenize_prompt_and_output,
    sft_microbatch_train_step,
    log_generations,
    compute_entropy
)
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from cs336_alignment.checkpointing import(
    seed_everything,
    install_sigterm_handler,
    restore_rng_state,
    resolve_resume_checkpoint,
    load_training_state,
    load_optimizer_state_dict,
    load_rng_state,
    get_model_dir,
    get_tokenizer_dir,
    save_checkpoint
)

def init_vllm(model_id,device,seed,gpu_memory_utilization):
    with patch("torch.distributed.get_world_size",return_value=1):
        return LLM(
            model=model_id,
            dtype=torch.bfloat16,
            enable_prefix_caching=True,
            enforce_eager=True,
            max_model_len=2048,
            gpu_memory_utilization=gpu_memory_utilization,
            seed=seed
        )

def load_policy_into_vllm_instance(policy,llm):
    # vLLM 0.19 runs the engine in a worker process; pass weights via a temp
    # HF checkpoint and ask the worker to reload from disk.
    tmp_dir=tempfile.mkdtemp(prefix="vllm_sync_",dir="/tmp")
    try:
        policy.save_pretrained(tmp_dir)
        llm.collective_rpc("reload_weights",kwargs={"weights_path":tmp_dir})
    finally:
        shutil.rmtree(tmp_dir,ignore_errors=True)
    if hasattr(llm,"reset_prefix_cache"):
        llm.reset_prefix_cache()
    print("\n[Sync] Policy weights synced to vLLM.")

def get_batch(tokenized_data,batch_size,device):
    total_len=len(tokenized_data["input_ids"])
    batch_indices=random.sample(range(total_len),batch_size)

    return {
        "input_ids":tokenized_data["input_ids"][batch_indices].to(device),
        "labels":tokenized_data["labels"][batch_indices].to(device),
        "response_mask":tokenized_data["response_mask"][batch_indices].to(device)
    }

def run_sft_experiment(args):
    grad_accum_steps = (
        args.gradient_accumulation_steps
        if args.gradient_accumulation_steps is not None
        else args.batch_size // args.micro_batch_size
    )
    assert args.save_every_steps>0 and args.eval_every_steps>0

    seed_everything(args.seed)
    install_sigterm_handler()

    # ---- 断点续训: 先定位 checkpoint, 再初始化 swanlab, 这样能续上同一个 run ----
    resume_dir=resolve_resume_checkpoint(args.output_dir,args.resume,prefix="checkpoint")
    resume_state=load_training_state(resume_dir) if resume_dir else {}
    start_step=int(resume_state.get("next_step",0)) if resume_dir else 0
    resume_run_id=resume_state.get("swanlab_run_id")

    if resume_dir:
        print(f"[Resume] 从 {resume_dir} 恢复: 已完成 {start_step}/{args.max_steps} 步")
    else:
        print("[Resume] 未指定 --resume, 从头开始训练")

    swanlab_kwargs=dict(project=args.swanlab_project,name=args.swanlab_run_name,config=vars(args),mode=args.swanlab_mode)
    if resume_run_id:
        swanlab_kwargs.update(id=resume_run_id,resume="allow")
    swanlab.init(**swanlab_kwargs)

    with open(args.prompt_path,"r") as f:
        r1_template=f.read().strip()

    model_source=str(get_model_dir(resume_dir)) if resume_dir else args.model_id
    tokenizer_source=str(get_tokenizer_dir(resume_dir)) if resume_dir else args.model_id
    print(f"Initializing Model: {model_source}")
    tokenizer=AutoTokenizer.from_pretrained(tokenizer_source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token=tokenizer.eos_token

    policy=AutoModelForCausalLM.from_pretrained(
        model_source,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="flash_attention_2"
    ).to(args.device)

    policy.gradient_checkpointing_enable()

    optimizer=AdamW(policy.parameters(),lr=args.lr)

    if resume_dir:
        optimizer_state=load_optimizer_state_dict(resume_dir,device=args.device)
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
            # 以本次命令行的 --lr 为准, 避免被 checkpoint 里的旧 lr 悄悄覆盖
            for group in optimizer.param_groups:
                group["lr"]=args.lr
            print(f"[Resume] 已恢复 optimizer 状态 (lr={args.lr})")
        else:
            print("[Resume] ⚠️ checkpoint 中没有 optimizer 状态, 将使用全新的 optimizer")

    print(f"Initializing vLLM on {args.vllm_device}...")
    vllm_inst=init_vllm(args.model_id,args.vllm_device,args.seed,args.vllm_gpu_util)

    print(f"Loading training data from {args.train_data_path}...")
    raw_train_data=[]
    with open(args.train_data_path,"r") as f:
        for line in f:
            raw_train_data.append(json.loads(line))

    if args.filter_correct:
        print("Filtering correct examples...")
        raw_train_data=[item for item in raw_train_data if item.get('is_correct',True)]
        print(f"Filtered data size: {len(raw_train_data)}")

    if args.dataset_size and args.dataset_size<len(raw_train_data):
        raw_train_data=random.sample(raw_train_data,args.dataset_size)
        print(f"Sampled subset size: {args.dataset_size}")

    print("Pre-tokenizing entire training dataset...")
    tokenized_train_data=tokenize_prompt_and_output(
        prompt_strs=[item['prompt'] for item in raw_train_data],
        output_strs=[item['response'] for item in raw_train_data],
        tokenizer=tokenizer
    )
    print(f"Tokenization complete. Total samples: {len(tokenized_train_data['input_ids'])}")

    print(f"Loading validation data from {args.val_data_path}...")
    val_prompts=[]
    val_ground_truths=[]
    with open(args.val_data_path,"r") as f:
        for i,line in enumerate(f):
            if i>=args.max_eval_samples:break
            item=json.loads(line)
            raw_a=item['answer']
            gold=raw_a.split("####")[-1].strip() if "####" in raw_a else raw_a.strip()
            formatted_prompt=r1_template.replace("{question}",item['question'])
            val_prompts.append(formatted_prompt)
            val_ground_truths.append(gold)

    eval_sampling_params=SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        stop=["</answer>"],
        include_stop_str_in_output=True
    )

    if start_step == 0:
        print(f"\n[Step 0] Starting Evaluation...")
        policy.eval()
        load_policy_into_vllm_instance(policy,vllm_inst)

        metrics=log_generations(
            vllm_model=vllm_inst,
            sampling_params=eval_sampling_params,
            prompts=val_prompts,
            ground_truths=val_ground_truths,
            reward_fn=r1_zero_reward_fn,
            step=0,
            log_prefix="eval"
        )
        print(f"Eval Accuracy: {metrics.get('eval/accuracy',0):.2%}")
        policy.train()
    else:
        print(f"[Resume] 跳过初始评估, 从 Step {start_step} 继续。")

    # 恢复随机数状态 (数据采样/分词已经在上面的初始化阶段完成, 此处只影响训练采样)
    if resume_dir:
        restore_rng_state(load_rng_state(resume_dir))

    def save_ckpt(step_number,next_step):
        state={
            "next_step":next_step,
            "step":step_number,
            "args":vars(args),
            "swanlab_run_id":swanlab.get_run().id if swanlab.has_run() else None,
        }
        saved_path=save_checkpoint(
            output_dir=args.output_dir,
            step=step_number,
            policy=policy,
            optimizer=optimizer,
            tokenizer=tokenizer,
            state=state,
            prefix="checkpoint",
            keep_last_n=args.keep_last_n_checkpoints,
        )
        print(f"[Checkpoint] 已保存: {saved_path}")
        return saved_path

    if start_step >= args.max_steps:
        print(f"[Resume] 已完成 {start_step}/{args.max_steps} 步, 无需继续训练。")
        swanlab.finish()
        return

    progress_bar=tqdm(range(start_step,args.max_steps),initial=start_step,total=args.max_steps,desc="SFT Steps")
    last_saved_step=start_step

    step=start_step-1
    try:
      for step in range(start_step,args.max_steps):

        accumulated_loss=0.0
        accumulated_entropy=0.0
        accumulated_res_entropy=0.0

        for _ in range(grad_accum_steps):
            batch=get_batch(tokenized_train_data,args.micro_batch_size,args.device)
            logits=policy(batch["input_ids"]).logits

            lse=torch.logsumexp(logits,dim=-1)
            target_logits=torch.gather(logits,-1,batch["labels"].unsqueeze(-1)).squeeze(-1)
            log_probs=target_logits-lse

            with torch.no_grad():
                token_entropy=compute_entropy(logits)
                valid_token_mask=(batch["labels"] != tokenizer.pad_token_id)
                current_res_mask=batch["response_mask"].bool()&valid_token_mask

                avg_res_entropy=token_entropy[current_res_mask].mean().item() if current_res_mask.any() else 0.0
                avg_global_entropy=token_entropy[valid_token_mask].mean().item()

            loss,_=sft_microbatch_train_step(
                policy_log_probs=log_probs,
                response_mask=batch["response_mask"],
                gradient_accumulation_steps=grad_accum_steps,
                normalize_constant=1.0
            )

            accumulated_loss+=loss.item()*grad_accum_steps
            accumulated_entropy+=avg_global_entropy
            accumulated_res_entropy+=avg_res_entropy

        torch.nn.utils.clip_grad_norm_(policy.parameters(),1.0)
        optimizer.step()
        optimizer.zero_grad()

        progress_bar.update(1)

        swanlab.log({
            "train/loss":accumulated_loss/grad_accum_steps,
            "train/global_entropy":accumulated_entropy/grad_accum_steps,
            "train/response_entropy":accumulated_res_entropy/grad_accum_steps,
            "train_step":step+1
        },step=step+1)

        if(step+1)%args.eval_every_steps==0:
            print(f"\n[Step {step+1}] Starting Evaluation...")
            policy.eval()
            load_policy_into_vllm_instance(policy,vllm_inst)

            metrics=log_generations(
                vllm_model=vllm_inst,
                sampling_params=eval_sampling_params,
                prompts=val_prompts,
                ground_truths=val_ground_truths,
                reward_fn=r1_zero_reward_fn,
                step=step+1,
                log_prefix="eval"
            )
            print(f"Eval Accuracy:{metrics.get('eval/accuracy',0):.2%}")
            policy.train()

        # 周期性保存可续训 checkpoint (模型 + optimizer + 随机数状态 + 训练进度)
        if (step+1)%args.save_every_steps==0:
            save_ckpt(step+1,next_step=step+1)
            last_saved_step=step+1

    except KeyboardInterrupt:
        print(f"\n[Interrupt] 收到中断信号, 正在保存 (已完成 {step} 步)...")
        if step+1 > last_saved_step:
            save_ckpt(step+1,next_step=max(step,start_step))
        else:
            print("[Interrupt] 当前进度已有 checkpoint, 无需重复保存。")
        raise
    finally:
        progress_bar.close()

    if last_saved_step != args.max_steps:
        save_ckpt(args.max_steps,next_step=args.max_steps)

    print("Training finished. Saving model...")
    save_name=f"sft_steps{args.max_steps}_subset{args.dataset_size}_filtered{args.filter_correct}"
    output_dir=os.path.join(args.output_dir,save_name)
    os.makedirs(output_dir,exist_ok=True)
    policy.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    swanlab.finish()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description="CS336 SFT Step-based Training")

    # 路径
    parser.add_argument("--model_id", type=str, default="models/Qwen2.5-Math-1.5B")
    parser.add_argument("--train_data_path", type=str, default="data/gsm8k/train_sft_reason_gsm8k_raw.jsonl")
    parser.add_argument("--val_data_path", type=str, default="data/gsm8k/test.jsonl")
    parser.add_argument("--prompt_path", type=str, default="cs336_alignment/prompts/r1_zero.prompt")
    parser.add_argument("--output_dir", type=str, default="results/checkpoints")
    parser.add_argument("--resume", type=str, nargs="?", const="auto", default=None,
                        help="断点续训: 传 auto 自动加载 output_dir 下最新的完整 checkpoint, 或传入具体 checkpoint 目录")
    parser.add_argument("--keep_last_n_checkpoints", type=int, default=0,
                        help="只保留最近 N 个 checkpoint (0 表示全部保留)")

    # 训练参数
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch_size", type=int, default=16, help="Logical Total Batch Size")
    parser.add_argument("--micro_batch_size", type=int, default=1, help="Physical GPU Batch Size")
    parser.add_argument("--max_steps", type=int, default=200, help="Total training steps") # 替换 epochs
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None, help="显式指定累积步数")

    # 实验设置
    parser.add_argument("--dataset_size", type=int, default=None)
    parser.add_argument("--filter_correct", action="store_true")

    # 硬件与评估
    parser.add_argument("--device", type=str, default="cuda:0")
    # 单 GPU 时，训练模型和 vLLM 共用同一张卡。降低 vLLM 预留显存，避免启动时 OOM。
    parser.add_argument("--vllm_device", type=str, default="cuda:0")
    parser.add_argument("--vllm_gpu_util", type=float, default=0.15)
    parser.add_argument("--eval_every_steps", type=int, default=20)
    parser.add_argument("--save_every_steps", type=int, default=100, help="每隔多少步保存一次可续训 checkpoint")
    parser.add_argument("--max_eval_samples", type=int, default=100)

    # SwanLab
    parser.add_argument("--swanlab_project", type=str, default="cs336-sft")
    parser.add_argument("--swanlab_run_name", type=str, default=None)
    parser.add_argument("--swanlab_mode", type=str, default=None,
                        choices=["online", "local", "offline", "disabled"],
                        help="SwanLab 运行模式; 不指定时读取 SWANLAB_MODE 环境变量, 默认 online")

    args = parser.parse_args()
    run_sft_experiment(args)





