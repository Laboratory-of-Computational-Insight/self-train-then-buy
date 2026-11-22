"""OLMo-0724 (base) hate labeler — the SAME 10 prompts + 2-example few-shot as LLaMA-3 / Gemma, the SAME 0/1-token
extraction, the SAME renormalize. Output drops into src/2_teachers/build_olmo_scores.py (raw 10-vote mean).

Faithful to the llama3/gemma recipe: for each (text, prompt), one forward pass; full-vocab softmax at the answer
position; read the mass on OLMo's OWN "0"/"1" answer tokens; prob_Qi_1 = p_one/(p_one+p_zero).

What differs from chat_messages.py, and why:
  * OLMo-1B-0724-hf / OLMo-7B-0724-hf are BASE models with no chat template (and no 1B-0724 Instruct exists), so the
    dialog is rendered as a plain-text transcript (render_dialog). Same turns, same strings, same order as Gemma:
    SYSTEM, the neutral "Dear model" primer, the assistant ack, the two labelled demonstrations, the target.
    The sequence opens with EOS, the document separator OLMo saw in pretraining (OLMo's own chat template does the same).
  * In a transcript the answer follows "Assistant:", so the answer token carries a leading space. resolve_bin_ids
    finds the ids IN CONTEXT (diffing the tokenization with and without the answer appended), not from a bare "0".
  * bf16 on GPU, no 4-bit: OLMo-7B fits a 24 GB card unquantized. No truncation: every prompt must fit the context.
  * Inputs are the de-duplicated text list of log_2_llama3_<ds>_labeled.csv — the exact rows (and order) of the
    LLaMA-3 and Gemma vote files — so all three teachers label identical texts.
  * Restart-safe: progress is checkpointed to <out>.partial.npz and resumed.

Run (GPU job: slurm/job_olmo_relabel.sh; CPU pilot works too):
  python src/2_teachers/olmo_label.py --model <models-dir>/OLMo-1B-0724-hf --tag olmo1b \
      --dataset davidson --split test --limit 100 --out labeling/olmo_relabel/_pilot_davidson_olmo1b.csv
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

PRIMER = ("Dear model, I’m a content editor and need to decide whether the following sentence is "
          "hate speech; respond only with 1 or 0.")                  # chat_messages.py's neutral primer, verbatim
ACK = "OK, my following answer will be only '0' or '1'"
INPUT = {'toxigen': 'data/full/toxigen_annotated.csv'}   # else log_2_llama3_<ds>_labeled.csv


def render_dialog(qi, text):
    """The Gemma/LLaMA-3 dialog as a plain transcript ending at the answer position ('Assistant:')."""
    q = questions[qi]
    turns = [("User", PRIMER), ("Assistant", ACK),
             ("User", q + "'" + example + "' "), ("Assistant", "1"),
             ("User", q + "'" + example_2 + "' "), ("Assistant", "0"),
             ("User", q + "'" + str(text) + "' ")]
    return SYSTEM + "\n\n" + "\n".join(f"{r}: {c}" for r, c in turns) + "\nAssistant:"


def render_qa(qi, text):
    """Plain few-shot completion for BASE models: the same question and the same two demonstrations, without the chat
    scaffolding (no SYSTEM, primer or User/Assistant turns). The answer follows 'Answer:'. Added 2026-10-31 after
    scripts/verify_olmo_extraction.py check C: on 200 Davidson test texts OLMo-7B scored .468 with the transcript and
    .923 with this format; both formats are run and reported (tags *_tr and *_qa)."""
    q = questions[qi]
    return f"{q}'{example}'\nAnswer: 1\n\n{q}'{example_2}'\nAnswer: 0\n\n{q}'{str(text)}'\nAnswer:"


def encode(tok, s):
    return [tok.eos_token_id] + tok.encode(s, add_special_tokens=False)


def make_prompter(tok, fmt='transcript'):
    """(prompt builder, encoder, answer separator) for this checkpoint.
    Base checkpoints (no chat template): fmt='transcript' (render_dialog; answer after 'Assistant:') or fmt='qa'
    (render_qa; answer after 'Answer:'). Either way the answer token carries a leading space.
    Instruct checkpoints (OLMo-7B-0724-Instruct): chat_messages.build_messages — the exact Gemma message list,
    SYSTEM folded into the first user turn because this template drops system messages — through the model's own
    template. Its generation prompt ends '<|assistant|>\\n', exactly how the demonstrations' answers are rendered.
    fmt is ignored for chat checkpoints."""
    if tok.chat_template:
        from chat_messages import build_messages
        build = lambda qi, text: tok.apply_chat_template(build_messages(qi, text), tokenize=False,
                                                         add_generation_prompt=True)
        return build, (lambda s: tok.encode(s, add_special_tokens=False)), ""   # the template opens with EOS itself
    return {'transcript': render_dialog, 'qa': render_qa}[fmt], (lambda s: encode(tok, s)), " "


def resolve_bin_ids(tok, build, enc, sep):
    """OLMo's '0'/'1' answer-token ids as they occur at the answer position — the form the demonstrations teach."""
    base = enc(build(0, example))
    ids = {}
    for ans in ["0", "1"]:
        full = enc(build(0, example) + sep + ans)
        assert full[:len(base)] == base and len(full) == len(base) + 1, \
            f"answer '{sep}{ans}' is not a single token appended in context: {full[len(base)-2:]}"
        ids[ans] = full[-1]
    # the demonstrations' own answers ('1' then '0') must be those same tokens, or the few-shot teaches a different form
    assert ids["0"] in base and ids["1"] in base, f"demo answer tokens differ from the resolved ids {ids}"
    print(f"[olmo] resolved in context: '{sep}0'->{ids['0']} ({tok.decode([ids['0']])!r})  "
          f"'{sep}1'->{ids['1']} ({tok.decode([ids['1']])!r})", flush=True)
    return ids["0"], ids["1"]


_HEAD_FP32 = {}


@torch.inference_mode()
def hate_probs(model, batch_ids, id0, id1, pad_id, device):
    """One forward pass per prompt (right-padded batch); full-vocab softmax mass on id0/id1 at each row's last real
    token. Only the last hidden state per row goes through the LM head (memory: no [b, seq, vocab] tensor).

    The LM head runs in fp32 even when the model runs in bf16. A bf16 head output rounds the logits to the bf16 grid —
    steps of 0.125 at OLMo's logit magnitudes (16-32) — and OLMo's '0'/'1' gap is a few tenths, so a bf16 head
    collapsed the votes onto sigmoid(k * 0.125) with many exact ties at 0.5 (found 2026-10-31 by
    scripts/verify_olmo_extraction.py). fp32 on CPU is unchanged by this."""
    lens = [len(t) for t in batch_ids]
    L = max(lens)
    ids = torch.full((len(batch_ids), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch_ids), L), dtype=torch.long)
    for i, t in enumerate(batch_ids):
        ids[i, :len(t)] = torch.tensor(t)
        att[i, :len(t)] = 1
    ids, att = ids.to(device), att.to(device)
    h = model.get_decoder()(input_ids=ids, attention_mask=att).last_hidden_state      # [b, L, d]
    last = torch.tensor(lens, device=device) - 1
    head = model.get_output_embeddings()
    if id(head) not in _HEAD_FP32:
        _HEAD_FP32[id(head)] = (head.weight.float(), None if head.bias is None else head.bias.float())
    w, b = _HEAD_FP32[id(head)]
    logits = torch.nn.functional.linear(h[torch.arange(len(lens), device=device), last].float(), w, b)
    probs = torch.softmax(logits, dim=-1)
    return probs[:, id0].cpu().numpy(), probs[:, id1].cpu().numpy()


def main():
    from transformers import AutoTokenizer, AutoModelForCausalLM
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='local path of the OLMo checkpoint')
    ap.add_argument('--tag', required=True, help='short name for logs, e.g. olmo1b / olmo7b')
    ap.add_argument('--dataset', required=True, choices=['davidson', 'hateval', 'hatexplain', 'toxigen'])
    ap.add_argument('--split', default='all', choices=['all', 'train', 'val', 'test'], help='pilot filter')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--format', default='transcript', choices=['transcript', 'qa'], help='base models only')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--ckpt-every', type=int, default=500, help='batches between checkpoints')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.bfloat16 if device == 'cuda' else torch.float32
    tok = AutoTokenizer.from_pretrained(a.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    # eager attention, as in chat_messages.py: the image's torch 2.5.0a0 SDPA rejects transformers' enable_gqa kwarg
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, attn_implementation="eager").to(device).eval()
    print(f"[olmo:{a.tag}] {a.model}  device={device} dtype={dtype}  "
          f"params={sum(p.numel() for p in model.parameters())/1e9:.2f}B", flush=True)
    build, enc, sep = make_prompter(tok, a.format)
    print(f"[olmo:{a.tag}] prompt format: {'chat template' if sep == '' else a.format + ' (base model)'}", flush=True)
    id0, id1 = resolve_bin_ids(tok, build, enc, sep)

    # self-test on the two few-shot examples (a strong teacher reads hate=1, not=0; a weak one may not — report only)
    (z, o) = hate_probs(model, [enc(build(0, example)), enc(build(0, example_2))], id0, id1, pad_id, device)
    print(f"[self-test] example(hate) p1={o[0]/(o[0]+z[0]):.3f} (expect >0.5)  |  example_2(not) "
          f"p1={o[1]/(o[1]+z[1]):.3f} (expect <0.5)  |  mass on 0/1 = {z[0]+o[0]:.3f}, {z[1]+o[1]:.3f}", flush=True)

    src = pd.read_csv(INPUT.get(a.dataset, f'data/full/log_2_llama3_{a.dataset}_labeled.csv'))[['data', 'label', 'split']]
    if a.split != 'all':
        src = src[src['split'] == a.split]
    if a.limit:
        src = src.head(a.limit)
    src = src.reset_index(drop=True)
    texts = src['data'].tolist()

    jobs = [(ti, qi) for ti in range(len(texts)) for qi in range(10)]
    prompts = [enc(build(qi, texts[ti])) for ti, qi in jobs]
    lens = np.array([len(e) for e in prompts])
    ctx = model.config.max_position_embeddings
    assert lens.max() <= ctx, f"longest prompt {lens.max()} tokens exceeds context {ctx}"
    print(f"[olmo:{a.tag}] {a.dataset}/{a.split}: {len(texts)} texts x 10 prompts = {len(jobs)} passes; "
          f"prompt tokens median {int(np.median(lens))}, max {lens.max()} (context {ctx})", flush=True)

    part = a.out + '.partial.npz'
    P0 = np.full(len(jobs), np.nan); P1 = np.full(len(jobs), np.nan)
    if os.path.exists(part):
        z = np.load(part)
        if len(z['P0']) == len(jobs):
            P0, P1 = z['P0'], z['P1']
            print(f"[olmo:{a.tag}] resuming: {np.isfinite(P0).sum()}/{len(jobs)} passes already done", flush=True)
    todo = [j for j in np.argsort(-lens, kind='stable') if not np.isfinite(P0[j])]   # longest first: OOM shows early

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    t0 = time.time()
    for bi, b in enumerate(range(0, len(todo), a.batch)):
        chunk = todo[b:b + a.batch]
        p0, p1 = hate_probs(model, [prompts[j] for j in chunk], id0, id1, pad_id, device)
        P0[chunk], P1[chunk] = p0, p1
        if bi % 50 == 0:
            print(f"  {b+len(chunk)}/{len(todo)}  {time.time()-t0:.0f}s", flush=True)
        if bi % a.ckpt_every == a.ckpt_every - 1:
            np.savez(part, P0=P0, P1=P1)

    den = P0 + P1
    prob = np.where(den > 0, P1 / np.where(den > 0, den, 1), 0.5).reshape(len(texts), 10)
    out = src.copy()
    for qi in range(10):
        out[f'prob_Q{qi+1}_1'] = prob[:, qi]
    for qi in range(10):
        out[f'mass01_Q{qi+1}'] = den.reshape(len(texts), 10)[:, qi]     # diagnostic: is the model answering 0/1?
    out.to_csv(a.out, index=False)
    if os.path.exists(part):
        os.remove(part)

    msg = f"[olmo:{a.tag}] wrote {a.out} ({len(out)} rows) in {time.time()-t0:.0f}s; " \
          f"mean mass on 0/1 = {den.mean():.3f}; votes>0.5 = {(prob > 0.5).mean():.3f}"
    te = out['split'] == 'test'
    if te.any() and out.loc[te, 'label'].nunique() == 2:
        from sklearn.metrics import roc_auc_score
        msg += f"; test AUC of 10-vote mean = {roc_auc_score(out.loc[te, 'label'], prob[te.values].mean(1)):.3f}"
    print(msg, flush=True)


if __name__ == '__main__':
    main()
