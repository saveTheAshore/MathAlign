import torch
import json
import random
import swanlab
import os
import argparse
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.optim import AdamW
from transformers import AutoModelForCausalLM,AutoTokenizer
from vllm import LLM,SamplingParams
from unittest.mock import patch
import tempfile
import shutil
from pathlib import Path

from mathalign.sft_utils import(
    tokenize_prompt_and_output,
    sft_microbatch_train_step,
    log_generations,
    compute_entropy
)
from mathalign.drgrpo_grader import r1_zero_reward_fn,question_only_reward_fn
from mathalign.checkpointing import(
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
    batch_indices=np.random.choice(total_len,batch_size,replace=True)

    return {
        "input_ids":tokenized_data["input_ids"][batch_indices].to(device),
        "labels":tokenized_data["labels"][batch_indices].to(device),
        "response_mask":tokenized_data["response_mask"][batch_indices].to(device)
    }

def load_math12k_dataset(path,prompt_template=None):
    df=pd.read_parquet(path)
    processed_items=[]
    for _,row in df.iterrows():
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
            gold_answer=full_sol.split('####')[-1].strip() if "####" in full_sol else full_sol.strip()
            processed_items.append({
                "prompt":prompt_template.replace("{question}",q_text),
                "gold":gold_answer
            })
    return processed_items

def retain_best_validation_model(checkpoint: Path, accuracy: float) -> None:
    """Keep the best round's inference files independently of resume checkpoint pruning."""
    directory = checkpoint.parent / "best_validation"
    directory.mkdir(exist_ok=True)
    pointer = directory / "selected.json"
    previous = json.loads(pointer.read_text()) if pointer.exists() else None
    if previous and accuracy <= previous["validation_accuracy"]:
        return

    candidate = Path(tempfile.mkdtemp(prefix=f"{checkpoint.name}-", dir=directory))
    try:
        shutil.copytree(get_model_dir(checkpoint), candidate / "model", copy_function=os.link)
        shutil.copytree(get_tokenizer_dir(checkpoint), candidate / "tokenizer", copy_function=os.link)
        temporary_pointer = candidate / "selection.json"
        training_state = load_training_state(checkpoint)
        selection = {
            "path": candidate.name,
            "round": training_state["next_ei_step"],
            "global_step": training_state["global_step"],
            "validation_accuracy": accuracy,
        }
        temporary_pointer.write_text(json.dumps(selection, indent=2) + "\n")
        temporary_pointer.replace(pointer)
    except Exception:
        shutil.rmtree(candidate)
        raise

    if previous:
        shutil.rmtree(directory / previous["path"])
    print(f"[EI] Best round checkpoint: {candidate} ({accuracy:.2%})", flush=True)


def run_expert_iteration(args):
    grad_accum_steps=args.batch_size//args.micro_batch_size
    assert args.save_every_steps>0 and args.eval_every_steps>0

    seed_everything(args.seed)
    install_sigterm_handler()

    # ---- 断点续训: 定位 checkpoint, 读取外层轮次 / 轮内步数 / 当前轮专家数据 ----
    resume_dir=resolve_resume_checkpoint(args.output_dir,args.resume,prefix="checkpoint")
    resume_state=load_training_state(resume_dir) if resume_dir else {}
    start_ei_step=int(resume_state.get("next_ei_step",0)) if resume_dir else 0
    start_inner_step=int(resume_state.get("inner_step",0)) if resume_dir else 0
    global_optim_step=int(resume_state.get("global_step",0)) if resume_dir else 0
    pending_expert_data=resume_state.get("expert_data") if resume_dir else None
    resume_run_id=resume_state.get("swanlab_run_id")

    if resume_dir:
        print(f"[Resume] 从 {resume_dir} 恢复: EI 第 {start_ei_step+1} 代, 轮内已完成 {start_inner_step} 步, global_step={global_optim_step}")
        if pending_expert_data:
            print(f"[Resume] 将复用当前轮已采样的 {len(pending_expert_data)} 条专家样本, 不重新 rollout")
    else:
        print("[Resume] 未指定 --resume, 从头开始训练")

    swanlab_kwargs=dict(project=args.swanlab_project,name=args.swanlab_run_name,config=vars(args),mode=args.swanlab_mode)
    if resume_run_id:
        swanlab_kwargs.update(id=resume_run_id,resume="allow")
    swanlab.init(**swanlab_kwargs)

    if 'r1' in args.prompt_path.lower():
        print("使用R1评估模版(零奖励函数)")
        reward_fn=r1_zero_reward_fn
    elif 'question_only' in args.prompt_path.lower():
        print("使用Question-Only评估模板")
        reward_fn=question_only_reward_fn
    else:
        raise ValueError("无法识别的评估模板,请确保prompt_path中包含'r1'或'question_only'以选择对应的奖励函数。")

    model_source=str(get_model_dir(resume_dir)) if resume_dir else args.model_id
    tokenizer_source=str(get_tokenizer_dir(resume_dir)) if resume_dir else args.model_id
    print(f"Initializing Model:{model_source}")
    tokenizer=AutoTokenizer.from_pretrained(tokenizer_source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token=tokenizer.eos_token

    policy=AutoModelForCausalLM.from_pretrained(
        model_source,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa"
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

    amp_ctx=torch.amp.autocast(device_type="cuda",dtype=torch.bfloat16)

    print(f"Initializing vLLM on {args.vllm_device}...")
    vllm_inst=init_vllm(args.model_id,args.vllm_device,args.seed,args.vllm_gpu_util)

    with open(args.prompt_path,"r") as f:
        prompt_template=f.read().strip()

    print("Loading data pools...")
    if 'math12k' in args.train_data_path.lower():
        question_pool=load_math12k_dataset(args.train_data_path,prompt_template)
        val_samples=load_math12k_dataset(args.val_data_path,prompt_template)[:args.max_eval_samples]
    elif 'gsm8k' in args.train_data_path.lower():
        question_pool=load_gsm8k_dataset(args.train_data_path,prompt_template)
        val_samples=load_gsm8k_dataset(args.val_data_path,prompt_template)[:args.max_eval_samples]
    else:
        raise ValueError("Unsupported dataset.Please use Math12k or GSM8K.")

    eval_params=SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        stop=["</answer>"],
        include_stop_str_in_output=True)
    rollout_params=SamplingParams(
        n=args.rollouts,
        temperature=1.0,
        max_tokens=args.max_tokens,
        min_tokens=4,stop=["</answer>"],
        include_stop_str_in_output=True)

    if start_ei_step == 0:
        print(f"\n[Step 0] 执行训练前初始评估...")
        policy.eval()
        load_policy_into_vllm_instance(policy,vllm_inst)
        metrics=log_generations(vllm_inst,eval_params,
                                [s['prompt'] for s in val_samples],
                                [s['gold'] for s in val_samples],
                                reward_fn,0,"eval")
        print(f"Initial Accuracy:{metrics.get('eval/accuracy',0):.2%}")
    else:
        print(f"[Resume] 跳过初始评估, 从 EI 第 {start_ei_step+1} 代继续。")

    # 恢复随机数状态 (数据池加载已完成, 此处只影响 rollout 采样和训练取 batch)
    if resume_dir:
        restore_rng_state(load_rng_state(resume_dir))

    def save_ckpt(next_ei_step,inner_step,expert_data):
        state={
            "next_ei_step":next_ei_step,
            "inner_step":inner_step,
            "global_step":global_optim_step,
            "expert_data":expert_data,
            "args":vars(args),
            "swanlab_run_id":swanlab.get_run().id if swanlab.has_run() else None,
        }
        saved_path=save_checkpoint(
            output_dir=args.output_dir,
            step=global_optim_step,
            policy=policy,
            optimizer=optimizer,
            tokenizer=tokenizer,
            state=state,
            prefix="checkpoint",
            keep_last_n=args.keep_last_n_checkpoints,
        )
        print(f"[Checkpoint] 已保存: {saved_path} (ei_step={next_ei_step}, inner_step={inner_step})")
        return saved_path

    if start_ei_step >= args.n_ei_steps:
        print(f"[Resume] 已完成 {start_ei_step}/{args.n_ei_steps} 代 EI, 无需继续训练。")
        swanlab.finish()
        return

    current_ei_step=start_ei_step-1
    current_expert_data=None
    completed_inner=0
    try:
      for ei_step in range(start_ei_step,args.n_ei_steps):
        current_ei_step=ei_step
        current_expert_data=None
        completed_inner=0
        print(f"\n{'='*20} 开始 EI 第{ei_step+1}代演化 {'='*20}")

        # 当前轮是上次中断前正在训练的轮次 -> 直接复用已采样的专家数据, 不再 rollout
        resuming_this_round=(
            ei_step == start_ei_step
            and start_inner_step > 0
            and pending_expert_data is not None
        )
        if resuming_this_round:
            expert_raw_data=pending_expert_data
            current_expert_data=expert_raw_data
            print(f">> [Resume] 复用当前轮已有的 {len(expert_raw_data)} 条专家样本, 跳过 rollout。")
            inner_start=start_inner_step
            completed_inner=start_inner_step
        else:
            policy.eval()
            load_policy_into_vllm_instance(policy,vllm_inst)

            batch_db=random.sample(question_pool,min(args.ei_batch_size,len(question_pool)))
            print(f">> 正在对 {len(batch_db)} 个问题进行采样 (G={args.rollouts})...")
            outputs=vllm_inst.generate([q['prompt'] for q in batch_db],rollout_params)

            expert_raw_data=[]
            success_question_num=0
            for i,output in enumerate(outputs):
                current_gold=batch_db[i]['gold']
                success_flag=0
                for candidate in output.outputs:
                    if reward_fn(candidate.text,current_gold)['reward']==1.0:
                        success_flag=1
                        expert_raw_data.append({"prompt":batch_db[i]['prompt'],"response":candidate.text})
                success_question_num+=success_flag

            success_rate=len(expert_raw_data)/(len(batch_db)*args.rollouts)

            print(f">> 采样成功率: {success_rate:.2%} | 获得专家样本: {len(expert_raw_data)} | 问题正确数量与比例: {success_question_num}/{success_question_num/len(batch_db)}")
            swanlab.log({"ei/success_rate":success_rate,
                         "ei/success_question_rate":success_question_num/len(batch_db),
                         "ei/collected_count":len(expert_raw_data),
                         "ei_step":ei_step+1},step=global_optim_step)
            inner_start=0
            current_expert_data=expert_raw_data
            completed_inner=0

        if len(expert_raw_data) == 0:
            print("本轮没有收集到正确的专家样本，跳过 SFT。")
            save_ckpt(next_ei_step=ei_step+1,inner_step=0,expert_data=None)
            current_expert_data=None
            completed_inner=0
            continue
        train_steps=(len(expert_raw_data)*args.epochs_per_ei)//args.batch_size
        train_steps=max(1,train_steps)

        print(f">> 正在对新数据进行预分词...")
        tokenized_expert_data=tokenize_prompt_and_output(
            [ex['prompt'] for ex in expert_raw_data],[ex['response'] for ex in expert_raw_data],tokenizer
        )

        print(f">> 启动SFT训练: 执行{train_steps}步更新(等效{args.epochs_per_ei} Epochs), 从轮内第 {inner_start} 步开始...")
        policy.train()
        pbar=tqdm(range(inner_start,train_steps),initial=inner_start,total=train_steps,desc=f"EI-{ei_step+1} Training")

        for inner in pbar:
            acc_loss,acc_glob_ent,acc_res_ent=0,0,0
            
            for _ in range(grad_accum_steps):
                batch=get_batch(tokenized_expert_data,args.micro_batch_size,args.device)

                with amp_ctx:
                    logits=policy(batch["input_ids"]).logits

                    lse=torch.logsumexp(logits,dim=-1)
                    target_logits=torch.gather(logits,-1,batch["labels"].unsqueeze(-1)).squeeze(-1)
                    log_probs=target_logits-lse

                    with torch.no_grad():
                        ent=compute_entropy(logits)
                        v_mask=(batch["labels"] != tokenizer.pad_token_id)
                        res_mask_bool=batch["response_mask"].bool() & v_mask
                        avg_res_ent=ent[res_mask_bool].mean().item() if res_mask_bool.any() else 0.0
                        avg_glob_ent=ent[v_mask].mean().item()

                    loss,_ = sft_microbatch_train_step(
                        policy_log_probs=log_probs,
                        response_mask=batch["response_mask"],
                        gradient_accumulation_steps=grad_accum_steps,
                        normalize_constant=1.0
                    )
                    acc_loss+=loss.item()*grad_accum_steps
                    acc_glob_ent+=avg_glob_ent
                    acc_res_ent+=avg_res_ent

            torch.nn.utils.clip_grad_norm_(policy.parameters(),1.0)
            optimizer.step()
            optimizer.zero_grad()
            global_optim_step+=1
            completed_inner=inner+1

            # 轮内周期性保存: 记录当前轮已完成步数和本轮专家数据, 恢复时可直接续上
            if global_optim_step % args.save_every_steps==0:
                save_ckpt(next_ei_step=ei_step,inner_step=completed_inner,expert_data=expert_raw_data)

            if global_optim_step%5==0:
                swanlab.log({
                    "train/loss":acc_loss/grad_accum_steps,
                    "train/global_entropy":acc_glob_ent/grad_accum_steps,
                    "train/response_entropy":acc_res_ent/grad_accum_steps,
                    "global_step":global_optim_step
                },step=global_optim_step)

            if global_optim_step % args.eval_every_steps==0:
                print(f"\n[Step {global_optim_step}] 训练中途评估...")
                policy.eval()

                load_policy_into_vllm_instance(policy,vllm_inst)

                metrics=log_generations(
                    vllm_inst,eval_params,
                    [s['prompt'] for s in val_samples],
                    [s['gold'] for s in val_samples],
                    reward_fn,
                    global_optim_step,
                    "eval"
                )
                policy.train()

        print(f">> 正在进行本轮迭代的验证...")
        policy.eval()
        load_policy_into_vllm_instance(policy,vllm_inst)
        metrics=log_generations(vllm_inst,eval_params,
                                [s['prompt'] for s in val_samples],
                                [s['gold'] for s in val_samples],
                                reward_fn,global_optim_step,"eval")
        print(f"Accuracy: {metrics.get('eval/accuracy',0):.2%}")

        # 本轮结束: 保存到轮次边界 (下一轮重新 rollout)
        round_checkpoint = save_ckpt(next_ei_step=ei_step+1,inner_step=0,expert_data=None)
        if args.save_best_validation_model:
            retain_best_validation_model(round_checkpoint, metrics["eval/accuracy"])
        current_expert_data=None
        completed_inner=0

        torch.cuda.empty_cache()

    except KeyboardInterrupt:
        print(f"\n[Interrupt] 收到中断信号, 正在保存 (EI 第 {current_ei_step+1} 代, 轮内已完成 {completed_inner} 步, global_step={global_optim_step})...")
        if current_expert_data is not None and completed_inner > 0:
            save_ckpt(next_ei_step=current_ei_step,inner_step=completed_inner,expert_data=current_expert_data)
        elif current_ei_step != start_ei_step or start_inner_step != 0:
            save_ckpt(next_ei_step=max(current_ei_step,start_ei_step),inner_step=0,expert_data=None)
        else:
            print("[Interrupt] 当前进度已有 checkpoint, 无需重复保存。")
        raise

    print("\nExpert Iteration 任务全部完成！")
    swanlab.finish()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MathAlign Expert Iteration Dynamic Step Training")
    
    # 路径配置
    parser.add_argument("--model_id", type=str, default="models/Qwen2.5-Math-1.5B")
    parser.add_argument("--train_data_path", type=str, default="data/gsm8k/train_split.jsonl")
    parser.add_argument("--val_data_path", type=str, default="data/gsm8k/validation.jsonl")
    parser.add_argument("--prompt_path", type=str, default="mathalign/prompts/r1_zero.prompt")
    parser.add_argument("--output_dir", type=str, default="results/ei_checkpoints")
    parser.add_argument("--resume", type=str, nargs="?", const="auto", default=None,
                        help="断点续训: 传 auto 自动加载 output_dir 下最新的完整 checkpoint, 或传入具体 checkpoint 目录")
    parser.add_argument("--keep_last_n_checkpoints", type=int, default=0,
                        help="只保留最近 N 个 checkpoint (0 表示全部保留)")
    parser.add_argument("--save_best_validation_model", action="store_true",
                        help="保留轮末验证准确率最高的模型和 tokenizer，平分时保留较早轮次")

    # 基础训练参数
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--micro_batch_size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_tokens", type=int, default=1024)
    
    # EI 动态参数
    parser.add_argument("--n_ei_steps", type=int, default=5, help="外层迭代轮数")
    parser.add_argument("--ei_batch_size", type=int, default=512, help="每一轮采样的题目数 Db")
    parser.add_argument("--rollouts", type=int, default=8, help="每一题生成的候选路径数 G")
    parser.add_argument("--epochs_per_ei", type=int, default=1, help="每一轮对新专家数据训练的次数")
    
    # 硬件与监控
    parser.add_argument("--device", type=str, default="cuda:0")
    # 单 GPU 时与训练模型共用 cuda:0，降低 vLLM 的显存预留。
    parser.add_argument("--vllm_device", type=str, default="cuda:0")
    parser.add_argument("--vllm_gpu_util", type=float, default=0.15)
    parser.add_argument("--max_eval_samples", type=int, default=100)
    parser.add_argument("--swanlab_project", type=str, default="mathalign-ei-dynamic")
    parser.add_argument("--swanlab_run_name", type=str, default=None)
    parser.add_argument("--swanlab_mode", type=str, default=None,
                        choices=["online", "local", "offline", "disabled"],
                        help="SwanLab 运行模式; 不指定时读取 SWANLAB_MODE 环境变量, 默认 online")
    parser.add_argument("--eval_every_steps", type=int, default=4)
    parser.add_argument("--save_every_steps", type=int, default=100, help="每隔多少个优化步保存一次可续训 checkpoint")

    args = parser.parse_args()
    run_expert_iteration(args)
