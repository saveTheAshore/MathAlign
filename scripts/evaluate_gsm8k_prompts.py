"""Evaluate the three assignment prompting baselines on GSM8K test."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mathalign.vllm_utils import VLLMServer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "allenai/OLMo-2-0425-1B"
PROMPTS = {
    "question_only": PROJECT_ROOT / "mathalign/prompts/question_only.prompt",
    "r1_zero": PROJECT_ROOT / "mathalign/prompts/r1_zero.prompt",
    "r1_zero_three_shot": PROJECT_ROOT
    / "mathalign/prompts/r1_zero_three_shot_gsm8k.prompt",
}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize", type=Path, metavar="JSONL", help="Summarize saved results without running inference.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data/gsm8k/test.jsonl")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results/gsm8k_prompt_eval.jsonl")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N examples, for a smoke test.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--gpu", type=int, default=0)
    return parser.parse_args()


def read_dataset(path: Path, limit: int | None) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as dataset_file:
        examples = [json.loads(line) for line in dataset_file if line.strip()]
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be positive")
        examples = examples[:limit]
    return examples


def prompt_for(template: str, question: str) -> str:
    return template.replace("{question}", question)


def category_for(metrics: dict[str, float]) -> str:
    if metrics["format_reward"] == 1.0 and metrics["answer_reward"] == 1.0:
        return "correct_and_formatted"
    if metrics["format_reward"] == 1.0:
        return "formatted_but_incorrect"
    return "format_error"


def evaluate_prompt(
    name: str,
    template: str,
    examples: list[dict[str, str]],
    server: VLLMServer,
    batch_size: int,
    max_tokens: int,
    seed: int,
) -> list[dict[str, Any]]:
    from mathalign.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn

    prompts = [prompt_for(template, example["question"]) for example in examples]
    sampling_params: dict[str, Any] = {
        "temperature": 1.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "n": 1,
        "seed": seed,
    }
    grader = question_only_reward_fn if name == "question_only" else r1_zero_reward_fn
    if name != "question_only":
        sampling_params["stop"] = ["</answer>"]
        sampling_params["include_stop_str_in_output"] = True

    generations = server.generate_completions(
        prompts,
        sampling_params,
        batch_size=batch_size,
    )
    records = []
    for index, (example, generation) in enumerate(zip(examples, generations, strict=True)):
        ground_truth = example["answer"].split("####")[-1].strip()
        metrics = grader(generation.text, ground_truth)
        records.append(
            {
                "prompt": name,
                "index": index,
                "question": example["question"],
                "ground_truth": ground_truth,
                "response": generation.text,
                "token_ids": generation.token_ids,
                "finish_reason": generation.finish_reason,
                "generated_tokens": len(generation.token_ids),
                "truncated": generation.finish_reason == "length",
                **metrics,
                "strict_accuracy": float(metrics.get("reward", 0.0) == 1.0),
                "answer_accuracy": float(metrics.get("answer_reward", 0.0) == 1.0),
                "format_accuracy": float(metrics.get("format_reward", 0.0) == 1.0),
                "category": category_for(metrics),
            }
        )
    return records


def summarize_results(path: Path) -> None:
    counts: dict[str, Counter[str]] = {}
    with path.open(encoding="utf-8") as results_file:
        for line in results_file:
            if not line.strip():
                continue
            record = json.loads(line)
            prompt_counts = counts.setdefault(record["prompt"], Counter())
            prompt_counts["total"] += 1
            prompt_counts["format_reward"] += record["format_reward"]
            prompt_counts["answer_reward"] += record["answer_reward"]
            prompt_counts["strict_accuracy"] += record["strict_accuracy"]
            prompt_counts["generated_tokens"] += record["generated_tokens"]
            prompt_counts["truncated"] += record["truncated"]
    for prompt, prompt_counts in counts.items():
        total = prompt_counts["total"]
        print(
            f"{prompt}: n={total}, "
            f"format_reward={prompt_counts['format_reward'] / total:.1%}, "
            f"answer_reward={prompt_counts['answer_reward'] / total:.1%}, "
            f"strict_accuracy={prompt_counts['strict_accuracy'] / total:.1%}, "
            f"avg_tokens={prompt_counts['generated_tokens'] / total:.1f}, "
            f"truncated={prompt_counts['truncated'] / total:.1%}"
        )


def main() -> None:
    args = parse_args()
    if args.summarize is not None:
        summarize_results(args.summarize)
        return

    from mathalign.vllm_utils import VLLMServer

    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    examples = read_dataset(args.data, args.limit)
    templates = {name: path.read_text(encoding="utf-8") for name, path in PROMPTS.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    server = VLLMServer(
        model_id=args.model,
        gpu=args.gpu,
        seed=args.seed,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    all_records = []
    server.start()
    try:
        for name, template in templates.items():
            print(f"Evaluating {name} on {len(examples)} examples", flush=True)
            records = evaluate_prompt(
                name,
                template,
                examples,
                server,
                args.batch_size,
                args.max_tokens,
                args.seed,
            )
            all_records.extend(records)
            counts = Counter(record["category"] for record in records)
            print(
                f"{name}: correct_and_formatted={counts['correct_and_formatted']}, "
                f"formatted_but_incorrect={counts['formatted_but_incorrect']}, "
                f"format_error={counts['format_error']}",
                flush=True,
            )
    finally:
        server.stop()

    with args.output.open("w", encoding="utf-8") as output_file:
        for record in all_records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Saved {len(all_records)} generations to {args.output}", flush=True)


if __name__ == "__main__":
    main()
