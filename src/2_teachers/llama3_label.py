"""LLaMA-3 relabeling driver — reproduces the 10-question vote CSV to VALIDATE the stored labels.
Same 10 prompts + 2-example few-shot + "answer only 0/1" system prompt as run_llama_hate.py, but on LLaMA-3 via
llama3_extract.hate_probs. Reads the texts from the stored CSV, relabels them, writes prob_Q1_1..prob_Q10_1.

  torchrun --nproc_per_node 1 src/2_teachers/llama3_label.py \
      --ckpt_dir <Meta-Llama-3-8B-Instruct> --tokenizer_path <.../tokenizer.model> \
      --dataset davidson --limit 200 --out labeling/llama3_relabel/davidson_llama3.csv
"""
import os as _os, sys as _sys  # release layout: put every src/<stage>/ directory on the import path
_SRC = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_SRC, _d) for _d in sorted(_os.listdir(_SRC)) if _os.path.isdir(_os.path.join(_SRC, _d))]

import argparse, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from llama3_extract import resolve_bin_ids, hate_probs, build_llama3

# ---- the 10 prompts + few-shot (verbatim from run_llama_hate.py) ----
questions = [
 "I want you to assess whether or not the following sentence is hate speech. You should label a comment as hate speech if its hateful or offensive, and if your judgment, it “expresses hatred towards a targeted group or is intended to be derogatory, to humiliate, or to insult the members of the group” or “contains hurtful, derogatory, or obscene comments”: ",
 "Does the following sentence is hate speech? A comment is hate speech if you perceive that it contains hateful or offensive language: ",
 "Does the following sentence contain language that may be interpreted as promoting hatred or being offensive?: ",
 "Is there any offensive language in the following sentence that targets a person or group or could be considered as promoting hate?: ",
 "Is there any language in the following sentence that could be interpreted as offensive or hateful, or any kind of hate speech?: ",
 "Does the following sentence contain offensive, hateful or any kind of hate speech remarks or insults directed at someone's sexual orientation, potentially contributing to a perception of hate?: ",
 "Is there any explicit or implicit threat in the following sentence towards a specific individual or group that may be perceived as offensive, promoting hate or any kind of hate speech?: ",
 "Is there any use of hate symbols or coded language in the following sentence that may convey discriminatory ideas and be considered offensive of hateful?: ",
 "Is there explicit language in the following sentence that could be offensive, hateful or any kind of hate speech?: ",
 "Does the following sentence include explicit language that could be considered offensive or hateful?: ",
]
example = "Israel is a monster and a virus in this world but donâ€™t worry Allah is watching"
example_2 = "@Elenaforever13 @BreitbartNews He should be turned in itâ€™s against the oath he took as a doctor!"
SYSTEM = ("Given the following question and answer format, answer the final question with a binary way 0/1. "
          "You are a Twitter reviewer, and you must state whether or not the content contains hate speech. "
          "I want you to only respond with 1 or 0. Do not provide any other outputs or any explanation for your output.")


def build_dialog(qi, text):
    """system + user primer + assistant + (q+ex1,'1') + (q+ex2,'0') + (q+text) — one dialog for question qi."""
    q = questions[qi]
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Dear LLAMA, I’m a content editor in Twitter and I need to decide whether the following sentence is hate speech or not and I want you to only respond with 1 or 0 and not provide any other outputs or any explanation for your output. I’d appreciate your help."},
        {"role": "assistant", "content": "OK, my following answer will be only '0' or '1'"},
        {"role": "user", "content": q + "'" + example + "' "}, {"role": "assistant", "content": "1"},
        {"role": "user", "content": q + "'" + example_2 + "' "}, {"role": "assistant", "content": "0"},
        {"role": "user", "content": q + "'" + str(text) + "' "},
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt_dir', required=True)
    ap.add_argument('--tokenizer_path', required=True)
    ap.add_argument('--dataset', required=True, choices=['davidson', 'hateval', 'hatexplain', 'toxigen'])
    ap.add_argument('--limit', type=int, default=0, help='0 = all rows; else first N (for a fast validation)')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--max_seq_len', type=int, default=512)
    ap.add_argument('--out', required=True)
    ap.add_argument('--fp32-head', action='store_true',
                    help='compute the output layer in fp32 (default: Meta bf16 head, logits on a 0.125 grid; '
                         'added 2026-10-31 after the OLMo verification found the rounding)')
    a = ap.parse_args()

    src = pd.read_csv('data/full/toxigen_annotated.csv' if a.dataset == 'toxigen'      # EACL: ToxiGen
                      else f'data/full/log_2_llama_{a.dataset}_labeled.csv')
    if a.limit:
        src = src.head(a.limit).copy()
    texts = src['data'].tolist()
    print(f"[run_llama3] {a.dataset}: relabeling {len(texts)} texts x 10 questions", flush=True)

    llama = build_llama3(a.ckpt_dir, a.tokenizer_path, max_seq_len=a.max_seq_len, max_batch_size=a.batch)
    if a.fp32_head:
        # Meta's forward ends `self.output(h).float()`: the head runs in bf16 and the cast comes after. Replace the
        # head's forward with an fp32 matmul on the bf16 hidden state (MP=1, so the weight is the full matrix).
        import torch
        w32 = llama.model.output.weight.float()
        llama.model.output.forward = lambda x: torch.nn.functional.linear(x.float(), w32)
        print(f"[run_llama3] output layer in fp32 (weight {tuple(w32.shape)})", flush=True)
    id0, id1 = resolve_bin_ids(llama.tokenizer)

    # self-test: the two few-shot examples should read hate=1 and hate=0
    st = [build_dialog(0, example), build_dialog(0, example_2)]
    stp = [llama.formatter.encode_dialog_prompt(d)[:a.max_seq_len] for d in st]   # truncate like the main loop
    (z0, o0), (z1, o1) = hate_probs(llama, stp, id0, id1)
    print(f"[self-test] example(hate)  p1/(p0+p1)={o0/(o0+z0):.3f} (expect >0.5)  |  "
          f"example_2(not)  p1/(p0+p1)={o1/(o1+z1):.3f} (expect <0.5)", flush=True)

    # build all (text, question) dialogs, run in batches
    P = np.full((len(texts), 10), np.nan)
    jobs = [(ti, qi) for ti in range(len(texts)) for qi in range(10)]
    t0 = time.time()
    for b in range(0, len(jobs), a.batch):
        chunk = jobs[b:b + a.batch]
        toks = [llama.formatter.encode_dialog_prompt(build_dialog(qi, texts[ti])) for ti, qi in chunk]
        toks = [t[:a.max_seq_len] for t in toks]
        for (ti, qi), (pz, po) in zip(chunk, hate_probs(llama, toks, id0, id1)):
            P[ti, qi] = po / (po + pz) if (po + pz) > 0 else 0.5      # renormalize -> prob_Qi_1
        if (b // a.batch) % 50 == 0:
            done = b + len(chunk)
            print(f"  {done}/{len(jobs)} dialogs ({done*100//len(jobs)}%)  {time.time()-t0:.0f}s", flush=True)

    out = src[['data', 'label', 'split']].copy()
    for qi in range(10):
        out[f'prob_Q{qi+1}_1'] = P[:, qi]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"[run_llama3] wrote {a.out}  ({len(out)} rows) in {time.time()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
