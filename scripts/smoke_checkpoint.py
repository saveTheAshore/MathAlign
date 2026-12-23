"""Check that a small language model can resume one optimizer step exactly."""

import argparse
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
)

from cs336_alignment.checkpointing import (
    get_model_dir,
    get_tokenizer_dir,
    load_optimizer_state_dict,
    load_rng_state,
    load_training_state,
    resolve_resume_checkpoint,
    restore_rng_state,
    save_checkpoint,
    seed_everything,
)


def train_step(model, optimizer, input_ids):
    optimizer.zero_grad()
    loss = model(input_ids, labels=input_ids).loss
    loss.backward()
    optimizer.step()
    return loss.detach()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    seed_everything(42)

    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2, "a": 3, "b": 4, "c": 5}
    raw_tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    raw_tokenizer.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw_tokenizer,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    config = GPT2Config(
        vocab_size=len(tokenizer), n_positions=16, n_embd=8, n_layer=1, n_head=2,
        bos_token_id=1, eos_token_id=1, pad_token_id=0,
    )
    model = GPT2LMHeadModel(config).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    inputs = torch.tensor([[3, 4, 5, 1], [4, 3, 5, 1]], device=device)
    train_step(model, optimizer, inputs)

    states = {
        "sft": ("checkpoint", {"next_step": 1, "step": 1}),
        "ei": ("checkpoint", {"next_ei_step": 1, "inner_step": 0, "global_step": 1}),
        "grpo": ("grpo_step", {"next_step": 1, "global_step": 1, "step": 1}),
    }
    with tempfile.TemporaryDirectory(prefix="cs336-checkpoint-smoke-") as temporary_dir:
        saved_paths = {}
        for name, (prefix, state) in states.items():
            folder = Path(temporary_dir) / name
            saved = save_checkpoint(folder, 1, model, optimizer, tokenizer, state, prefix=prefix)
            assert resolve_resume_checkpoint(folder, "auto", prefix=prefix) == saved
            assert load_training_state(saved) == state
            saved_paths[name] = saved

        expected_python_rng = random.random()
        expected_numpy_rng = np.random.rand()
        expected_torch_rng = torch.rand(3, device=device)
        expected_loss = train_step(model, optimizer, inputs)
        expected_parameters = model.state_dict()

        for name, saved in saved_paths.items():
            restored_model = AutoModelForCausalLM.from_pretrained(
                get_model_dir(saved), local_files_only=True,
            ).to(device).train()
            restored_tokenizer = AutoTokenizer.from_pretrained(
                get_tokenizer_dir(saved), local_files_only=True,
            )
            assert restored_tokenizer.encode("a b") == tokenizer.encode("a b")
            restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1e-3)
            restored_optimizer.load_state_dict(load_optimizer_state_dict(saved, device=device))
            restore_rng_state(load_rng_state(saved))
            assert random.random() == expected_python_rng
            assert np.random.rand() == expected_numpy_rng
            assert torch.equal(torch.rand(3, device=device), expected_torch_rng)

            actual_loss = train_step(restored_model, restored_optimizer, inputs)
            torch.testing.assert_close(actual_loss, expected_loss, rtol=0.0, atol=0.0)
            for key, parameter in restored_model.state_dict().items():
                torch.testing.assert_close(parameter, expected_parameters[key], rtol=0.0, atol=0.0)
            print(f"{name}: resume PASS ({device}, loss={actual_loss.item()})")


if __name__ == "__main__":
    main()
