"""LLaMA-3 · the 0/1 token-probability extraction (the llama2 hack, ported to llama3's tiktoken tokenizer).

The stock llama3 generation.py does NOT extract the "0"/"1" masses. This module adds that on top of the Meta
reference model, WITHOUT touching the stock file: it loads the model via the stock `Llama.build`, then reads the
softmax mass on llama3's OWN "0"/"1" token ids at the answer position.

Faithfulness: llama2 took the MAX over the generated span of softmax['0']/softmax['1']. With the "answer only 0/1"
system prompt the model emits a single answer token, so that span is length 1 → the answer-position read here is
identical. We renormalize p1/(p0+p1) downstream (combine_votes_lr.py), giving prob_Qi_0 + prob_Qi_1 = 1 exactly as
in the stored CSVs. (Equivalently prob_Qi_1 = softmax([logit_0, logit_1])[1] = sigmoid(logit_1 − logit_0).)
"""
import sys, torch


def resolve_bin_ids(tokenizer):
    """llama3 tiktoken ids for the bare '0' and '1' answer tokens (NOT llama2's 29900/29896)."""
    def one_id(s):
        ids = tokenizer.encode(s, bos=False, eos=False)
        assert len(ids) == 1, f"'{s}' is not a single token: {ids}"
        return ids[0]
    id0, id1 = one_id("0"), one_id("1")
    print(f"[llama3_extract] resolved token ids: '0'->{id0}  '1'->{id1}", flush=True)
    return id0, id1


@torch.inference_mode()
def hate_probs(llama, prompt_tokens, id0, id1):
    """Single forward pass per prompt; return per-prompt (p_zero, p_one) = full-vocab softmax mass on the
    '0'/'1' tokens at the answer position. Right-pad is safe: the causal mask makes position L-1 ignore padding."""
    model = llama.model
    bsz = len(prompt_tokens)
    lens = [len(t) for t in prompt_tokens]
    maxlen = max(lens)
    tokens = torch.zeros((bsz, maxlen), dtype=torch.long, device="cuda")
    for i, t in enumerate(prompt_tokens):
        tokens[i, : len(t)] = torch.tensor(t, dtype=torch.long, device="cuda")
    logits = model.forward(tokens, 0)                       # [bsz, maxlen, vocab]
    out = []
    for i, L in enumerate(lens):
        probs = torch.softmax(logits[i, L - 1].float(), dim=-1)
        out.append((float(probs[id0]), float(probs[id1])))
    return out


def build_llama3(ckpt_dir, tokenizer_path, max_seq_len=512, max_batch_size=16):
    """Import the stock Meta llama3 package and build the model (MP=1 via torchrun)."""
    from llama import Llama                                  # the Meta reference package (on PYTHONPATH)
    return Llama.build(ckpt_dir=ckpt_dir, tokenizer_path=tokenizer_path,
                       max_seq_len=max_seq_len, max_batch_size=max_batch_size)
