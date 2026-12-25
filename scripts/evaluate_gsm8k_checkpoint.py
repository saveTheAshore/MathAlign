"""Evaluate a local GSM8K checkpoint with the shared greedy R1 protocol."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from mathalign.drgrpo_grader import r1_zero_reward_fn

ROOT=Path(__file__).resolve().parents[1]

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--model',required=True)
 p.add_argument('--data',type=Path,default=ROOT/'data/gsm8k/test.jsonl')
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--limit',type=int)
 p.add_argument('--batch-size',type=int,default=32)
 p.add_argument('--max-tokens',type=int,default=1024)
 p.add_argument('--gpu-memory-utilization',type=float,default=.85)
 a=p.parse_args()
 rows=[json.loads(line) for line in a.data.open() if line.strip()]
 if a.limit: rows=rows[:a.limit]
 template=(ROOT/'mathalign/prompts/r1_zero.prompt').read_text().strip()
 prompts=[template.replace('{question}',r['question']) for r in rows]
 gold=[r['answer'].split('####')[-1].strip() for r in rows]
 model_path=Path(a.model).resolve()
 tokenizer_path=model_path
 if (model_path/'model').is_dir() and (model_path/'tokenizer').is_dir():
  tokenizer_path=model_path/'tokenizer'
  model_path=model_path/'model'
 tokenizer=AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True)
 tokenized_prompts=[{'prompt_token_ids':tokenizer.encode(prompt,add_special_tokens=False)} for prompt in prompts]
 if any(not prompt['prompt_token_ids'] for prompt in tokenized_prompts):
  raise ValueError('Tokenizer produced an empty prompt')
 llm=LLM(model=str(model_path),tokenizer=str(tokenizer_path),dtype='bfloat16',seed=42,enforce_eager=True,enable_prefix_caching=True,max_model_len=2048,gpu_memory_utilization=a.gpu_memory_utilization)
 params=SamplingParams(temperature=0,max_tokens=a.max_tokens,stop=['</answer>'],include_stop_str_in_output=True)
 a.output.parent.mkdir(parents=True,exist_ok=True)
 total={'n':0,'strict':0,'answer':0,'format':0,'tokens':0,'truncated':0}
 with a.output.open('w') as out:
  for start in range(0,len(rows),a.batch_size):
   batch=llm.generate(tokenized_prompts[start:start+a.batch_size],params,use_tqdm=False)
   for offset,result in enumerate(batch):
    i=start+offset; gen=result.outputs[0]; scores=r1_zero_reward_fn(gen.text,gold[i])
    record={'index':i,'question':rows[i]['question'],'ground_truth':gold[i],'response':gen.text,'token_ids':gen.token_ids,'finish_reason':gen.finish_reason,'generated_tokens':len(gen.token_ids),'truncated':gen.finish_reason=='length','strict_accuracy':float(scores['reward']),'answer_accuracy':float(scores['answer_reward']),'format_accuracy':float(scores['format_reward'])}
    out.write(json.dumps(record,ensure_ascii=False)+'\n')
    total['n']+=1; total['strict']+=record['strict_accuracy']; total['answer']+=record['answer_accuracy']; total['format']+=record['format_accuracy']; total['tokens']+=record['generated_tokens']; total['truncated']+=record['truncated']
   out.flush()
   print(f'completed {min(start+len(batch),len(rows))}/{len(rows)}',flush=True)
 summary={'n':total['n'],'strict_accuracy':total['strict']/total['n'],'answer_accuracy':total['answer']/total['n'],'format_accuracy':total['format']/total['n'],'mean_generated_tokens':total['tokens']/total['n'],'truncation_rate':total['truncated']/total['n']}
 a.output.with_suffix('.summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
