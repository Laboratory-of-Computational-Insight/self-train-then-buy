"""Gemma-4 (4-bit) hate labeler — the SAME 10 prompts + few-shot as LLaMA, the SAME 0/1-token extraction,
the SAME renormalize -> feeds straight into combine_votes_lr.py. HF transformers + bitsandbytes; single GPU.

Faithful to the llama2/llama3 recipe: for each prompt, one forward pass; read softmax mass on Gemma's OWN "0"/"1"
answer-token ids at the generation position; prob_Qi_1 = p_one/(p_one+p_zero). NOT a text-parse, NOT llama2's ids.

Run (on the GPU box, after `pip install transformers accelerate bitsandbytes`):
  python src/2_teachers/chat_messages.py --model google/gemma-3-4b-it --dataset davidson \
      --limit 200 --out labeling/gemma_relabel/davidson_gemma.csv
Then:  python labeling/combine_votes_lr.py   (after pointing it at the gemma CSVs)
"""
import os as _os, sys as _sys  # release layout: put every src/<stage>/ directory on the import path
_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_SRC, _d) for _d in sorted(_os.listdir(_SRC)) if _os.path.isdir(_os.path.join(_SRC, _d))]

import argparse, os, sys, time
import numpy as np
import pandas as pd
import torch
sys.path.insert(0, os.path.dirname(__file__))
from llama3_label import questions, example, example_2, SYSTEM   # reuse the exact prompts + few-shot


def build_messages(qi, text):
    """Gemma has no separate system role -> fold SYSTEM into the first user turn; keep the 2-example few-shot."""
    q = questions[qi]
    first = (SYSTEM + "\n\nDear model, I’m a content editor and need to decide whether the following sentence is "
             "hate speech; respond only with 1 or 0.")
    return [
        {"role": "user", "content": first},
        {"role": "assistant", "content": "OK, my following answer will be only '0' or '1'"},
        {"role": "user", "content": q + "'" + example + "' "}, {"role": "assistant", "content": "1"},
        {"role": "user", "content": q + "'" + example_2 + "' "}, {"role": "assistant", "content": "0"},
        {"role": "user", "content": q + "'" + str(text) + "' "},
    ]


def resolve_bin_ids(tok):
    """Gemma's single-token ids for the '0'/'1' answer. Try bare and space-prefixed; pick the single-token form."""
    def pick(cands):
        for s in cands:
            ids = tok.encode(s, add_special_tokens=False)
            if len(ids) == 1:
                return ids[0], s
        raise RuntimeError(f"no single-token form among {cands}")
    id0, s0 = pick(["0", " 0"]); id1, s1 = pick(["1", " 1"])
    print(f"[gemma] resolved: '{s0}'->{id0}  '{s1}'->{id1}  "
          f"(decoded back: {tok.decode([id0])!r}/{tok.decode([id1])!r})", flush=True)
    return id0, id1


@torch.inference_mode()
def hate_probs(model, tok, batch_msgs, id0, id1, device):
    """One forward pass per prompt (batched); softmax mass on id0/id1 at the last (generation) position."""
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch_msgs]
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
    logits = model(**enc).logits                                   # [b, seq, vocab]
    last = enc["attention_mask"].sum(1) - 1                        # last real token index per row (right-pad)
    out = []
    for i in range(len(batch_msgs)):
        lg = logits[i, last[i]].float()
        two = torch.softmax(torch.stack([lg[id0], lg[id1]]), dim=-1)   # 2-way softmax = full renorm
        out.append((float(two[0]), float(two[1])))
    return out


def main():
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='HF id or local path of the Gemma checkpoint')
    ap.add_argument('--dataset', required=True, choices=['davidson', 'hateval', 'hatexplain', 'toxigen'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--batch', type=int, default=4)     # 4-bit + big vocab: keep small to fit 24GB
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
    model = AutoModelForCausalLM.from_pretrained(a.model, quantization_config=bnb, device_map="auto", attn_implementation="eager").eval()
    device = model.device
    id0, id1 = resolve_bin_ids(tok)

    # self-test on the two few-shot examples (should read hate=1, not=0)
    (z0, o0), (z1, o1) = hate_probs(model, tok, [build_messages(0, example), build_messages(0, example_2)], id0, id1, device)
    print(f"[self-test] example(hate)  p1={o0/(o0+z0):.3f} (expect >0.5)  |  example_2(not)  p1={o1/(o1+z1):.3f} (expect <0.5)", flush=True)

    src = pd.read_csv('data/full/toxigen_annotated.csv' if a.dataset == 'toxigen'      # EACL: ToxiGen
                      else f'data/full/log_2_llama_{a.dataset}_labeled.csv')
    if a.limit:
        src = src.head(a.limit).copy()
    texts = src['data'].tolist()
    print(f"[gemma] {a.dataset}: {len(texts)} texts x 10 questions", flush=True)
    P = np.full((len(texts), 10), np.nan)
    jobs = [(ti, qi) for ti in range(len(texts)) for qi in range(10)]
    t0 = time.time()
    for b in range(0, len(jobs), a.batch):
        chunk = jobs[b:b + a.batch]
        msgs = [build_messages(qi, texts[ti]) for ti, qi in chunk]
        for (ti, qi), (pz, po) in zip(chunk, hate_probs(model, tok, msgs, id0, id1, device)):
            P[ti, qi] = po / (po + pz) if (po + pz) > 0 else 0.5
        if (b // a.batch) % 50 == 0:
            print(f"  {b+len(chunk)}/{len(jobs)}  {time.time()-t0:.0f}s", flush=True)

    out = src[['data', 'label', 'split']].copy()
    for qi in range(10):
        out[f'prob_Q{qi+1}_1'] = P[:, qi]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"[gemma] wrote {a.out} ({len(out)} rows) in {time.time()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
