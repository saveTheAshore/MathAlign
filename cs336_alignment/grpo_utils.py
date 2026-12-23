from __future__ import annotations

import torch
from typing import Callable,List,Dict,Tuple,Literal,Optional,TYPE_CHECKING
import torch
from typing import List,Dict,Callable
from transformers import PreTrainedTokenizer
import torch.nn.functional as F
from transformers import PreTrainedModel
import numpy as np
import swanlab
if TYPE_CHECKING:
    from vllm import LLM,SamplingParams

def compute_group_normalized_rewards(
    reward_fn:Callable[[str,str],Dict[str,float]],
    rollout_responses:List[str],
    repeated_ground_truths:List[str],
    group_size:int,
    advantage_eps:float=1e-8,
    normalize_by_std:bool=True
)->Tuple[torch.Tensor,torch.Tensor,Dict[str,float]]:

    assert len(rollout_responses)==len(repeated_ground_truths),"Response 和 Ground Truth 数量必须一致"
    assert len(rollout_responses)%group_size==0,"总样本数必须是group_size的整数倍"

    raw_rewards_list=[]

    for response,truth in zip(rollout_responses,repeated_ground_truths):
        score_dict = reward_fn(response,truth)

        raw_rewards_list.append(score_dict["reward"])

    raw_rewards=torch.tensor(raw_rewards_list,dtype=torch.float32)

    num_questios=raw_rewards.shape[0]//group_size

    grouped_rewards=raw_rewards.view(num_questios,group_size)

    group_means=grouped_rewards.mean(dim=1,keepdim=True)

    if normalize_by_std:
        group_stds=grouped_rewards.std(dim=1,keepdim=True)

        advantages=(grouped_rewards-group_means)/(group_stds+advantage_eps)
    else:
        advantages=grouped_rewards-group_means

    advantages=advantages.view(-1)

    metadata={
        "mean_reward":raw_rewards.mean().item(),
        "std_reward":raw_rewards.std().item(),
        "max_reward":raw_rewards.max().item(),
        "min_reward":raw_rewards.min().item(),
        "mean_advantage":advantages.mean().item()
    }

    return advantages,raw_rewards,metadata

def compute_native_policy_gradient_loss(
    raw_rewards_or_advantages:torch.Tensor,
    policy_log_probs:torch.Tensor
)->torch.Tensor:
    
    weighted_log_probs=raw_rewards_or_advantages*policy_log_probs
    
    loss=-weighted_log_probs

    return loss

def compute_group_no_clip_loss(
    advantages:torch.Tensor,
    policy_log_probs:torch.Tensor,
    old_log_probs:torch.Tensor
)->tuple[torch.Tensor,dict[str,torch.Tensor]]:
    log_ratio=policy_log_probs-old_log_probs
    ratio=torch.exp(log_ratio)

    loss=-(ratio*advantages)

    with torch.no_grad():
        surr1=ratio*advantages
        cliprange=0.2
        ratio_clipped=torch.clamp(ratio,1.0-cliprange,1.0+cliprange)
        surr2=ratio_clipped*advantages

        clipped_mask=(surr2<surr1).float()
        clip_fraction=clipped_mask.mean()

        metadata={
            "ratio_mean":ratio.mean(),
            "ratio_max":ratio.max(),
            "ratio_min":ratio.min(),
            "clip_fraction":clip_fraction
        }

        return loss,metadata

def compute_grpo_clip_loss(
    advantages:torch.Tensor,
    policy_log_probs:torch.Tensor,
    old_log_probs:torch.Tensor,
    cliprange:float
)->tuple[torch.Tensor,dict[str,torch.Tensor]]:

    log_ratio=policy_log_probs-old_log_probs
    ratio=torch.exp(log_ratio)

    surr1=ratio*advantages

    ratio_clipped=torch.clamp(ratio,1.0-cliprange,1.0+cliprange)
    surr2=ratio_clipped*advantages

    loss=-torch.min(surr1,surr2)

    with torch.no_grad():
        clipped_mask=(surr2<surr1).float()
        clip_fraction=clipped_mask.mean()

        metadata={
            "clip_fraction":clip_fraction,
            "ratio_mean":ratio.mean(),
            "ratio_max":ratio.max(),
            "ratio_min":ratio.min()
        }

    return loss,metadata

def compute_policy_gradient_loss(
    policy_log_probs:torch.Tensor,
    loss_type:Literal["no_baseline","reinforce_with_baseline","grpo_clip","grpo_no_clip"],
    raw_rewards:Optional[torch.Tensor]=None,
    advantages:Optional[torch.Tensor]=None,
    old_log_probs:Optional[torch.Tensor]=None,
    cliprange:Optional[float]=None
)->Tuple[torch.Tensor,Dict[str,torch.Tensor]]:
    metadata={}

    if loss_type=="no_baseline":
        assert raw_rewards is not None,"no_baseline 模式必须提供 raw_rewards"

        loss=compute_native_policy_gradient_loss(
            raw_rewards_or_advantages=raw_rewards,
            policy_log_probs=policy_log_probs
        )
    elif loss_type=="reinforce_with_baseline":
        assert advantages is not None,"reinforce_with_baseline 模式必须提供 advantages"

        loss=compute_native_policy_gradient_loss(
            raw_rewards_or_advantages=advantages,
            policy_log_probs=policy_log_probs
        )

    elif loss_type=="grpo_clip":
        assert advantages is not None,"grpo_clip 模式必须提供 advantages"
        assert old_log_probs is not None,"grpo_clip 模式必须提供 old_log_probs"
        assert cliprange is not None,"grpo_clip 模式必须提供 cliprange"

        loss,grpo_metadata=compute_grpo_clip_loss(
            advantages=advantages,
            policy_log_probs=policy_log_probs,
            old_log_probs=old_log_probs,
            cliprange=cliprange
        )
        metadata.update(grpo_metadata)

    elif loss_type=="grpo_no_clip":
        assert advantages is not None and old_log_probs is not None
        loss,grpo_metadata=compute_group_no_clip_loss(
            advantages=advantages,
            policy_log_probs=policy_log_probs,
            old_log_probs=old_log_probs
        )
        metadata.update(grpo_metadata)

    else:
        raise ValueError(f"不支持的 loss_type:{loss_type}")

    return loss,metadata

def masked_normalize(
    tensor:torch.Tensor,
    mask:torch.Tensor,
    normalize_constant:float,
    dim:int|None=None
)->torch.Tensor:

    masked_tensor=tensor*mask

    total_sum=torch.sum(masked_tensor,dim=dim)

    return total_sum/normalize_constant

def masked_mean(
    tensor:torch.Tensor,
    mask:torch.Tensor,
    dim:Optional[int]=None,
)->torch.Tensor:
    mask=mask.to(tensor.dtype)

    masked_sum=torch.sum(tensor*mask,dim=dim)

    mask_count=torch.sum(mask,dim=dim)

    # 全零 mask 的行（如空 response）分母为 0，clamp 到 1：
    # 此时 masked_sum 也是 0，结果自然为 0，且梯度安全（mask=0 处梯度本来为 0）
    mask_count=mask_count.clamp(min=1.0)

    return masked_sum/mask_count

def grpo_microbtch_train_step(
    policy_log_probs:torch.Tensor,
    response_mask:torch.Tensor,
    gradient_accumulation_steps:int,
    loss_type:Literal["no_baseline","reinforce_with_baseline","grpo_no_clip"],
    raw_rewards:Optional[torch.Tensor]=None,
    advantages:Optional[torch.Tensor]=None,
    old_log_probs:Optional[torch.Tensor]=None,
    cliprange:Optional[float]=None,
    constant_normalizer:Optional[float]=None,
    length_norm_type="mask_mean"
)->Tuple[torch.Tensor,Dict[str,torch.Tensor]]:
    per_token_loss,loss_metadata=compute_policy_gradient_loss(
        policy_log_probs=policy_log_probs,
        loss_type=loss_type,
        raw_rewards=raw_rewards,
        advantages=advantages,
        old_log_probs=old_log_probs,
        cliprange=cliprange
    )

    if length_norm_type=="mask_dapo":
        total_masked_loss=(per_token_loss*response_mask).sum()
        scaled_loss=total_masked_loss/(constant_normalizer+1e-8)

        microbatch_loss=scaled_loss*gradient_accumulation_steps

    elif length_norm_type=="mask_normalize":
        per_example_loss=(per_token_loss*response_mask).sum(dim=1)/constant_normalizer
        microbatch_loss=per_example_loss.mean()
        scaled_loss=microbatch_loss/gradient_accumulation_steps

    else:
        per_example_loss=masked_mean(per_token_loss,response_mask,dim=1)

        microbatch_loss=per_example_loss.mean()
        scaled_loss=microbatch_loss/gradient_accumulation_steps

    scaled_loss.backward()

    metadata={
        "loss":microbatch_loss.detach()
    }

    metadata.update(loss_metadata)

    return scaled_loss,metadata

def log_generations(
    vllm_model:LLM,
    sampling_params:SamplingParams,
    prompts:List[str],
    ground_truths:List[str],
    reward_fn:Callable[[str,str],Dict[str,float]],
    step:int,
    log_prefix:str="eval"
):
    outputs=vllm_model.generate(prompts,sampling_params)

    table_data=[]
    all_lengths=[]
    correct_lengths=[]
    incorrect_lengths=[]
    total_reward=0
    total_format_reward=0
    total_answer_reward=0

    for i,output in enumerate(outputs):
        generated_text=output.outputs[0].text
        gold_answer=ground_truths[i]

        scores=reward_fn(generated_text,gold_answer)

        r=scores.get("reward",0.0)
        fr=scores.get("format_reward",0.0)
        ar=scores.get("answer_reward",0.0)

        resp_len=len(generated_text)
        all_lengths.append(resp_len)

        if r>0.5:
            correct_lengths.append(resp_len)
        else:
            incorrect_lengths.append(resp_len)

        total_reward+=r
        total_format_reward+=fr
        total_answer_reward+=ar

        if i<10:
            table_data.append([
                step,
                prompts[i],
                generated_text,
                gold_answer,
                r,fr,ar
            ])

    metrics={
        f"{log_prefix}/accuracy":total_reward/len(prompts),
        f"{log_prefix}/format_score":total_format_reward/len(prompts),
        f"{log_prefix}/answer_score":total_answer_reward/len(prompts),
        f"{log_prefix}/avg_length":np.mean(all_lengths),
        f"{log_prefix}/avg_length_correct":np.mean(correct_lengths) if correct_lengths else 0,
        f"{log_prefix}/avg_length_incorrect":np.mean(incorrect_lengths) if incorrect_lengths else 0,
        f"{log_prefix}_step":step
    }

    if swanlab.has_run():
        if table_data:
            columns = ["grpo_step", "prompt", "response", "ground_truth", "reward", "format_reward", "answer_reward"]
            table=swanlab.echarts.Table()
            table.add(columns,table_data)
            swanlab.log({f"{log_prefix}/samples":table},step=step)
        swanlab.log(metrics,step=step)

    print(f"Step {step}: Accuracy: {metrics[f'{log_prefix}/accuracy']:.4f}, Avg Len: {metrics[f'{log_prefix}/avg_length']:.1f}")

    return metrics
