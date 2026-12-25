"""Verify Base model CUDA generation and the training policy's vLLM weight reload."""

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams

from mathalign.train_grpo import load_policy_into_vllm_instance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/Qwen2.5-Math-1.5B")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.2)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    policy = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True,
        # The GPU image does not require the optional flash-attn package.
        # SDPA is provided by PyTorch and exercises the same CUDA model path.
        attn_implementation="sdpa",
    ).to("cuda:0").eval()
    prompt = Path("mathalign/prompts/r1_zero.prompt").read_text().replace(
        "{question}", "What is 2 plus 2?",
    )
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")

    with torch.inference_mode():
        generated = policy.generate(
            **inputs, max_new_tokens=8, do_sample=False, pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = generated[0, inputs.input_ids.shape[1]:]
    assert new_tokens.numel() > 0
    print("Transformers CUDA generation:", repr(tokenizer.decode(new_tokens)), flush=True)

    llm = LLM(
        model=args.model, dtype="bfloat16", seed=42, enforce_eager=True,
        enable_prefix_caching=True, max_model_len=256, max_num_seqs=2,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    params = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
    baseline = llm.generate([prompt], params, use_tqdm=False)[0]
    assert baseline.outputs[0].token_ids
    assert baseline.prompt_token_ids == inputs.input_ids[0].tolist()
    before_token = baseline.outputs[0].token_ids[0]
    print("vLLM Base generation:", repr(baseline.outputs[0].text), flush=True)

    # Change an output token absent from the prompt so the tied embedding does
    # not affect its hidden state. Only the in-memory policy is changed.
    target = next(token for token in range(1000, 1100)
                  if token != before_token and token not in baseline.prompt_token_ids)
    with torch.no_grad():
        hidden = policy.model(**inputs, use_cache=False).last_hidden_state[0, -1]
        policy.get_output_embeddings().weight[target].copy_(hidden * 10)
        expected_token = policy(**inputs, use_cache=False).logits[0, -1].argmax().item()
    assert expected_token == target

    load_policy_into_vllm_instance(policy, llm)
    after_token = llm.generate(
        [prompt], SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True),
        use_tqdm=False,
    )[0].outputs[0].token_ids[0]
    assert after_token == expected_token and after_token != before_token, (
        f"Weight reload mismatch: before={before_token}, expected={expected_token}, "
        f"vLLM={after_token}"
    )
    print(f"Weight reload PASS: {before_token} -> {after_token} (policy={expected_token})", flush=True)


if __name__ == "__main__":
    main()
