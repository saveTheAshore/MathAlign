"""Create a deterministic train/validation split from GSM8K JSONL data."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path

def main() -> None:
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,default=Path('data/gsm8k/train.jsonl'))
    p.add_argument('--train-output',type=Path,default=Path('data/gsm8k/train_split.jsonl'))
    p.add_argument('--validation-output',type=Path,default=Path('data/gsm8k/validation.jsonl'))
    p.add_argument('--validation-size',type=int,default=750)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    rows=[json.loads(x) for x in args.input.read_text().splitlines() if x.strip()]
    if not 0 < args.validation_size < len(rows): raise ValueError('validation size must be between 1 and dataset size')
    indices=list(range(len(rows))); random.Random(args.seed).shuffle(indices)
    val_set=set(indices[:args.validation_size])
    train=[row for i,row in enumerate(rows) if i not in val_set]
    val=[row for i,row in enumerate(rows) if i in val_set]
    for path,data in ((args.train_output,train),(args.validation_output,val)):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in data))
    print(f'train={len(train)} validation={len(val)} seed={args.seed}')
    print(f'train_output={args.train_output} validation_output={args.validation_output}')
if __name__=='__main__': main()
