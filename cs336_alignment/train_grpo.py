import torch
import json
import random
import swanlab
import os
import argparse
import numpy as np
import re
import pandas as pd
from tqdm import tqdm
from torch.optim import AdamW
from transformers import AutoModelForCausalLM,AutoTokenizer
from vllm import LLM,SamplingParams
from unittest.mock import patch
import tempfile
import shutil

from cs336_alignment.sft_utils import(
    tokenize_prompt_and_output,
    get_response_log_probs
)
from cs336_alignment.grpo_utils import(
    compute_group_normalized_rewards,
    grpo_microbtch_train_step,
    log_generations
)
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn,question_only_reward_fn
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

def load_math12k_dataset(path,prompt_template=None):
    df=pd.read_parquet(path)
    processed_items=[]
    for _, row in df.iterrows():
        q_text=row['problem']
        gold_answer=row['answer']

        if gold_answer:
            processed_items.append({
                "prompt":prompt_template.replace("{question}",q_text),
                "gold":gold_answer
            })
    return processed_items


def load_gsm8k_dataset(path,prompt_template=None):
    processed_items=[]
    with open(path,"r") as f:
        for line in f:
            item=json.loads(line)
            q_text=item['question']
            full_sol=item['answer']
            gold_answer=full_sol.split('####')[-1].strip() if '####' in full_sol else full_sol.strip()
            processed_items.append({
                "prompt":prompt_template.replace("{question}",q_text),
                "gold":gold_answer
            })
    return processed_items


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

def run_grpo_training(args):
    assert args.train_batch_size%args.gradient_accumulation_steps==0
    micro_train_batch_size=args.train_batch_size//args.gradient_accumulation_steps

    assert args.rollout_batch_size%args.group_size==0
    assert args.save_every_steps>0 and args.eval_every_steps>0

    n_prompts_per_rollout=args.rollout_batch_size//args.group_size

    seed_everything(args.seed)
    install_sigterm_handler()

    # ---- 断点续训: 先定位 checkpoint, 再初始化 swanlab, 这样能续上同一个 run ----
    resume_dir=resolve_resume_checkpoint(args.output_dir,args.resume,prefix="grpo_step")
    resume_state=load_training_state(resume_dir) if resume_dir else {}
    start_step=int(resume_state.get("next_step",0)) if resume_dir else 0
    global_step=int(resume_state.get("global_step",0)) if resume_dir else 0
    resume_run_id=resume_state.get("swanlab_run_id")

    if resume_dir:
        print(f"[Resume] 从 {resume_dir} 恢复: 已完成 {start_step} 个 GRPO Step, global_step={global_step}")
    else:
        print("[Resume] 未指定 --resume, 从头开始训练")

    swanlab_kwargs=dict(project=args.swanlab_project,name=args.swanlab_run_name,config=vars(args),mode=args.swanlab_mode)
    if resume_run_id:
        swanlab_kwargs.update(id=resume_run_id,resume="allow")
    swanlab.init(**swanlab_kwargs)

    if args.prompt_style == "question_only":
        active_reward_fn = question_only_reward_fn
        print("Using [Question-Only] reward function.")
    else:
        active_reward_fn = r1_zero_reward_fn
        print("Using [R1-Zero] reward function.")

    print(f"Loading prompt template from {args.prompt_path}...")
    with open(args.prompt_path, "r") as f:
        prompt_template = f.read().strip()

    if 'math12k' in args.train_data_path.lower():
        questions_pool = load_math12k_dataset(args.train_data_path, prompt_template)
        val_samples = load_math12k_dataset(args.test_data_path, prompt_template)[:args.max_eval_samples]
    elif 'gsm8k' in args.train_data_path.lower():
        questions_pool = load_gsm8k_dataset(args.train_data_path, prompt_template)
        val_samples = load_gsm8k_dataset(args.test_data_path, prompt_template)[:args.max_eval_samples]
    else:
        raise ValueError("Unsupported dataset. Please use Math12K or GSM8K.")
    print(f"Total training questions: {len(questions_pool)}")

    # 定义评估用的采样参数 
    eval_sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.sampling_max_tokens,
        stop=["</answer>"],
        include_stop_str_in_output=True
    )

     # 3. 初始化模型
    model_source=str(get_model_dir(resume_dir)) if resume_dir else args.model_id
    tokenizer_source=str(get_tokenizer_dir(resume_dir)) if resume_dir else args.model_id
    print(f"Initializing Policy Model: {model_source}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

    policy = AutoModelForCausalLM.from_pretrained(
        model_source,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2"
    ).to(args.device)
    # 开启梯度检查点
    policy.gradient_checkpointing_enable()

    optimizer = AdamW(policy.parameters(), lr=args.lr, weight_decay=0.0)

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
    vllm_inst = init_vllm(args.model_id, args.vllm_device, args.seed, args.vllm_gpu_util)

    if start_step == 0:
        print(f"\n[GRPO Step 0] Starting Initial Evaluation (Baseline)...")
        policy.eval()
        # 第一次同步初始权重
        load_policy_into_vllm_instance(policy, vllm_inst)

        metrics = log_generations(
            vllm_model=vllm_inst,
            sampling_params=eval_sampling_params,
            prompts=[s['prompt'] for s in val_samples],
            ground_truths=[s['gold'] for s in val_samples],
            reward_fn=active_reward_fn ,
            step=0, # 显式记为第 0 步
            log_prefix="eval"
        )
        print(f"[GRPO Step 0] Initial Eval Accuracy: {metrics.get('eval/accuracy', 0):.2%}")
        policy.train()
    else:
        print(f"[Resume] 跳过 baseline 评估, 从 GRPO Step {start_step} 继续。")

    # 训练采样参数
    rollout_sampling_params = SamplingParams(
        n=args.group_size,
        temperature=args.sampling_temperature,
        max_tokens=args.sampling_max_tokens,
        min_tokens=args.sampling_min_tokens,
        stop=["</answer>"],
        include_stop_str_in_output=True
    )

    # 恢复 python/numpy/torch 随机数状态, 让后续 random.sample / permutation 尽量与未中断时一致
    if resume_dir:
        restore_rng_state(load_rng_state(resume_dir))

    def save_ckpt(step_number,next_step,current_global_step):
        state={
            "next_step":next_step,
            "global_step":current_global_step,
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
            prefix="grpo_step",
            keep_last_n=args.keep_last_n_checkpoints,
        )
        print(f"[Checkpoint] 已保存: {saved_path}")
        return saved_path

    if start_step >= args.n_grpo_steps:
        print(f"[Resume] 已完成 {start_step}/{args.n_grpo_steps} 个 GRPO Step, 无需继续训练。")
        swanlab.finish()
        return

    progress_bar = tqdm(range(start_step,args.n_grpo_steps),initial=start_step,total=args.n_grpo_steps,desc="GRPO Steps")
    last_saved_step=start_step

    step=start_step-1
    try:
      for step in range(start_step,args.n_grpo_steps):
        policy.eval()

        load_policy_into_vllm_instance(policy,vllm_inst)

        current_batch_questions=random.sample(questions_pool,n_prompts_per_rollout)
        prompts=[q['prompt'] for q in current_batch_questions]
        golds=[q['gold'] for q in current_batch_questions]

        outputs=vllm_inst.generate(prompts,rollout_sampling_params)

        flat_prompts=[]
        flat_responses=[]
        flat_golds=[]

        for i,output in enumerate(outputs):
            for candidate in output.outputs:
                flat_prompts.append(prompts[i])
                flat_responses.append(candidate.text)
                flat_golds.append(golds[i])

        advantages,raw_rewards,reward_meta=compute_group_normalized_rewards(
            reward_fn=active_reward_fn,
            rollout_responses=flat_responses,
            repeated_ground_truths=flat_golds,
            group_size=args.group_size,
            advantage_eps=args.advantage_eps,
            normalize_by_std=args.use_std_normalization
        )

        swanlab.log({
            "rollout/mean_reward":reward_meta['mean_reward'],
            "rollout/max_reward":reward_meta['max_reward'],
            "roll_step":step+1
        },step=step+1)

        print(f">> 正在进行长度过滤(MAX:{args.max_len})...")

        valid_indices=[
            i for i,(p,r) in enumerate(zip(flat_prompts,flat_responses))
            if len(tokenizer.encode(p+r,add_special_tokens=False)) <= args.max_len
        ]

        num_valid=len(valid_indices)
        if num_valid == 0:
            print(f"⚠️ 警告: 当前批次所有样本均超过 {args.max_len}，跳过训练。")
            continue

        if num_valid < args.train_batch_size:
            gap=args.train_batch_size-num_valid
            print(f"⚠️ 有效样本({num_valid})不足，随机补齐缺口({gap})...")
            extra_indices=np.random.choice(valid_indices,size=gap,replace=True)
            final_indices=valid_indices+extra_indices.tolist()
        else:
            final_indices=valid_indices

        filter_prompts=[flat_prompts[i] for i in final_indices]
        filter_responses=[flat_responses[i] for i in final_indices]

        advantages=advantages[final_indices].to(args.device)
        raw_rewards=raw_rewards[final_indices].to(args.device)

        all_inputs=tokenize_prompt_and_output(filter_prompts,filter_responses,tokenizer)
        all_input_ids=all_inputs['input_ids'].to(args.device)
        all_labels=all_inputs['labels'].to(args.device)
        all_masks=all_inputs['response_mask'].to(args.device)

        print(f">> 处理完成: 采样 {len(flat_responses)} -> 有效训练样本 {all_input_ids.size(0)}")

        policy.eval()
        with torch.no_grad():
            old_log_probs_list=[]
            for i in range(0,all_input_ids.size(0),micro_train_batch_size):
                batch_ids=all_input_ids[i:i+micro_train_batch_size]
                batch_lbls=all_labels[i:i+micro_train_batch_size]
                res=get_response_log_probs(policy,batch_ids,batch_lbls)
                old_log_probs_list.append(res['log_probs'])
            old_log_probs=torch.cat(old_log_probs_list,dim=0)

        del old_log_probs_list
        torch.cuda.empty_cache()

        actual_train_size=all_input_ids.size(0)
        num_updates_per_epoch=actual_train_size//args.train_batch_size

        if num_updates_per_epoch==0:
            print("⚠️ 剩余样本不足一个训练 Batch，跳过此步更新。")
            continue

        policy.train()
        for epoch in range(args.epochs_per_rollout_batch):
            dataset_indices=np.random.permutation(actual_train_size)

            for update_step in range(num_updates_per_epoch):
                logical_batch_start=update_step*args.train_batch_size
                logical_batch_end=(update_step+1)*args.train_batch_size
                logical_indices=dataset_indices[logical_batch_start:logical_batch_end]

                if args.length_norm_type == "mask_dapo":
                    norm_val=all_masks[logical_indices].sum().item()
                    acc_steps_to_pass=1
                elif args.length_norm_type=="mask_normalize":
                    norm_val=args.max_len

                    acc_steps_to_pass=args.gradient_accumulation_steps
                else:
                    norm_val=1.0
                    acc_steps_to_pass=args.gradient_accumulation_steps

                optimizer.zero_grad()

                batch_loss=0
                batch_clip_frac=0
                batch_avg_response_entropy=0
                batch_avg_global_entropy=0
                batch_ratio_mean=0


                for micro_step in range(args.gradient_accumulation_steps):
                    m_start=micro_step*micro_train_batch_size
                    m_end=(micro_step+1)*micro_train_batch_size
                    micro_indices=logical_indices[m_start:m_end]

                    mb_input_ids=all_input_ids[micro_indices]
                    mb_labels=all_labels[micro_indices]
                    mb_masks=all_masks[micro_indices]
                    mb_advs=advantages[micro_indices].unsqueeze(1)
                    mb_old_lps=old_log_probs[micro_indices]
                    mb_raw_r=raw_rewards[micro_indices].unsqueeze(1)


                    res=get_response_log_probs(
                        policy,mb_input_ids,mb_labels,return_token_entropy=True
                    )

                    _,loss_meta = grpo_microbtch_train_step(
                        policy_log_probs=res['log_probs'],
                        response_mask=mb_masks,
                        gradient_accumulation_steps=acc_steps_to_pass,
                        loss_type=args.loss_type,
                        raw_rewards=mb_raw_r,
                        advantages=mb_advs,
                        old_log_probs=mb_old_lps,
                        cliprange=0.2,
                        length_norm_type=args.length_norm_type,
                        constant_normalizer=norm_val
                    )

                    with torch.no_grad():
                        token_entropy=res['token_entropy']
                        valid_token_mask=(mb_labels != tokenizer.pad_token_id)
                        current_res_mask=mb_masks.bool() & valid_token_mask

                        avg_res_entropy=token_entropy[current_res_mask].mean().item() if current_res_mask.any() else 0.0
                        avg_global_entropy=token_entropy[valid_token_mask].mean().item()


                    batch_loss+=loss_meta['loss'].item()
                    batch_clip_frac+=loss_meta.get('clip_fraction',0)
                    batch_avg_response_entropy+=avg_res_entropy
                    batch_avg_global_entropy+=avg_global_entropy
                    batch_ratio_mean+=loss_meta.get('ratio_mean',0)

                grad_norm=torch.nn.utils.clip_grad_norm_(policy.parameters(),1.0)
                optimizer.step()
                global_step+=1

                # --- 日志记录 ---
                if global_step % 5 == 0:
                    swanlab.log({
                        "train/loss": batch_loss / args.gradient_accumulation_steps,
                        "train/clip_fraction": batch_clip_frac / args.gradient_accumulation_steps,
                        "train_step": global_step,
                        "train/grad_norm": grad_norm.item(),
                        "train/response_entropy": batch_avg_response_entropy / args.gradient_accumulation_steps,
                        "train/global_entropy": batch_avg_global_entropy / args.gradient_accumulation_steps,
                        "train/ratio_mean": batch_ratio_mean / args.gradient_accumulation_steps,
                    }, step=step + 1)

        progress_bar.update(1)
        torch.cuda.empty_cache()

        # 1. 评估逻辑 (每隔 args.eval_every_steps 个 GRPO Step)
        if (step + 1) % args.eval_every_steps == 0:
            print(f"\n[GRPO Step {step + 1}] Starting Evaluation...")
            policy.eval() 
            load_policy_into_vllm_instance(policy, vllm_inst)
            
            metrics = log_generations(
                vllm_model=vllm_inst,
                sampling_params=eval_sampling_params,
                prompts=[s['prompt'] for s in val_samples],
                ground_truths=[s['gold'] for s in val_samples],
                reward_fn=active_reward_fn ,
                step=step + 1,
                log_prefix="eval"
            )
            print(f"[GRPO Step {step + 1}] Eval Accuracy: {metrics.get('eval/accuracy', 0):.2%}")
            policy.train()

        # 2. 保存逻辑 (模型 + optimizer + 随机数状态 + 训练进度)
        if (step + 1) % args.save_every_steps == 0:
            print(f"Saving checkpoint at step {step + 1}...")
            save_ckpt(step+1,next_step=step+1,current_global_step=global_step)
            last_saved_step=step+1

    except KeyboardInterrupt:
        # 当前这个 GRPO step 还没走完, 恢复时从 step 重新开始 (不丢已完成的 step)
        print(f"\n[Interrupt] 收到中断信号, 正在保存 (已完成 {step} 个 step, global_step={global_step})...")
        if step + 1 > last_saved_step:
            save_ckpt(step+1,next_step=max(step,start_step),current_global_step=global_step)
        else:
            print("[Interrupt] 当前进度已有 checkpoint, 无需重复保存。")
        raise
    finally:
        progress_bar.close()

    if last_saved_step != args.n_grpo_steps:
        save_ckpt(args.n_grpo_steps,next_step=args.n_grpo_steps,current_global_step=global_step)

    print("GRPO Training Finished.")
    swanlab.finish()
            

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 路径
    parser.add_argument("--model_id", type=str, default="models/Qwen2.5-Math-1.5B")
    parser.add_argument("--train_data_path", type=str, default="data/gsm8k/train.jsonl")
    parser.add_argument("--test_data_path", type=str, default="data/gsm8k/test.jsonl")
    
    parser.add_argument("--prompt_path", type=str, default="cs336_alignment/prompts/r1_zero.prompt")
    parser.add_argument("--output_dir", type=str, default="results/grpo_checkpoints")
    parser.add_argument("--resume", type=str, nargs="?", const="auto", default=None,
                        help="断点续训: 传 auto 自动加载 output_dir 下最新的完整 checkpoint, 或传入具体 checkpoint 目录")
    parser.add_argument("--keep_last_n_checkpoints", type=int, default=0,
                        help="只保留最近 N 个 checkpoint (0 表示全部保留)")

    # 核心超参数
    parser.add_argument("--n_grpo_steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--rollout_batch_size", type=int, default=256)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--train_batch_size", type=int, default=256)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=128)
    parser.add_argument("--epochs_per_rollout_batch", type=int, default=1)
    
    # 采样参数
    parser.add_argument("--sampling_temperature", type=float, default=1.0)
    parser.add_argument("--sampling_max_tokens", type=int, default=1024)
    parser.add_argument("--sampling_min_tokens", type=int, default=4)
    parser.add_argument("--max_len", type=int, default=2048)
    
    # GRPO 特定
    parser.add_argument("--advantage_eps", type=float, default=1e-6)
    parser.add_argument("--use_std_normalization", action="store_true", help="Enable std normalization")
    parser.add_argument("--loss_type", type=str, default="grpo_clip")
    parser.add_argument("--length_norm_type", type=str, default="mask_mean")
    
    # 硬件与评估
    parser.add_argument("--device", type=str, default="cuda:0")
    # 单 GPU 时与训练模型共用 cuda:0，降低 vLLM 的显存预留。
    parser.add_argument("--vllm_device", type=str, default="cuda:0")
    parser.add_argument("--vllm_gpu_util", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_every_steps", type=int, default=8)
    parser.add_argument("--save_every_steps", type=int, default=100)
    parser.add_argument("--max_eval_samples", type=int, default=2000)

    # Prompt与奖励函数
    parser.add_argument("--prompt_style", type=str, default="r1_zero", choices=["r1_zero", "question_only"], 
                    help="选择提示词风格和对应的奖励函数")
    
    # SwanLab
    parser.add_argument("--swanlab_project", type=str, default="cs336-grpo")
    parser.add_argument("--swanlab_run_name", type=str, default=None)
    parser.add_argument("--swanlab_mode", type=str, default=None,
                        choices=["online", "local", "offline", "disabled"],
                        help="SwanLab 运行模式; 不指定时读取 SWANLAB_MODE 环境变量, 默认 online")

    args = parser.parse_args()
    run_grpo_training(args)