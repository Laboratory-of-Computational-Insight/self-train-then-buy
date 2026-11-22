"""Official uncertainty-decomposition acquisition policies for the BERT+LLaMA committee.

For a 2-member committee with per-class probs p_B, p_L (P(class 1)):
  total (predictive) entropy H(pbar)         = uncertainty of the average prediction
  aleatoric  = mean member entropy           = E[H(p_i)]           (irreducible data noise)
  epistemic  = H(pbar) - mean member entropy = BALD mutual info    (model disagreement, reducible)
             == Jensen-Shannon divergence(p_B, p_L) == mean KL-to-consensus   (all identical for 2 members)

'epistemic' is the OFFICIAL committee-disagreement / query-by-committee measure (Houlsby 2011; Kendall&Gal 2017;
McCallum&Nigam 1998 KL-to-mean vote entropy). It supersedes the ad-hoc 'high_conf_disagree' filter.
Higher score => acquire first (more informative / more uncertain).
"""
import numpy as np


def binent(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def _kl(a, b):
    """Binary KL divergence KL(Bern(a) || Bern(b)) in bits."""
    a = np.clip(np.asarray(a, dtype=float), 1e-9, 1 - 1e-9)
    b = np.clip(np.asarray(b, dtype=float), 1e-9, 1 - 1e-9)
    return a * np.log2(a / b) + (1 - a) * np.log2((1 - a) / (1 - b))


def uncertainty_components(p_bert, p_llama):
    """Return (total_entropy, aleatoric, epistemic) per sample."""
    pbar = 0.5 * (p_bert + p_llama)
    htot = binent(pbar)
    alea = 0.5 * (binent(p_bert) + binent(p_llama))
    return htot, alea, htot - alea            # epistemic = BALD = JS = KL-to-mean


def uncertainty_score(policy, p_bert, p_llama, rng=None):
    """Per-sample acquisition score (higher => pick first). p_bert, p_llama = P(class 1)."""
    p_bert = np.asarray(p_bert, dtype=float); p_llama = np.asarray(p_llama, dtype=float)
    cB = np.maximum(p_bert, 1 - p_bert); cL = np.maximum(p_llama, 1 - p_llama)
    htot, alea, epist = uncertainty_components(p_bert, p_llama)
    if policy == 'random':
        return (rng.random(len(p_bert)) if rng is not None else np.random.random(len(p_bert)))
    # --- disagreement measured as divergence (the OFFICIAL replacement for DAS / high_conf_disagree) ---
    if policy in ('jsd', 'epistemic'):  return epist                                # Jensen-Shannon = BALD = MI
    if policy == 'kld':                 return _kl(p_bert, p_llama) + _kl(p_llama, p_bert)   # symmetric KL
    if policy == 'kl_bl':               return _kl(p_bert, p_llama)                 # directional KL(BERT||LLaMA)
    if policy == 'kl_lb':               return _kl(p_llama, p_bert)                 # directional KL(LLaMA||BERT)
    # --- uncertainty decomposition ---
    if policy == 'total_entropy':       return htot                                 # total predictive uncertainty
    if policy == 'aleatoric':           return alea                                 # data noise (contrast)
    if policy == 'bert_entropy':        return binent(p_bert)                        # single-model ENTROPY (Dan's ask)
    if policy == 'llama_entropy':       return binent(p_llama)                        # single-model ENTROPY, other arch
    # NOTE: a 'bert_margin' policy would be redundant. For binary p, H(p) is a strictly decreasing
    # function of the margin |2p-1|, so ranking by bert entropy and by bert margin is IDENTICAL.
    # Do not spend GPU on it as a "second single-model baseline" -- use llama_entropy instead.
    # --- legacy references ---
    if policy == 'disagreement':        return np.abs(p_bert - p_llama)              # DAS (our original proxy)
    if policy == 'high_conf_disagree':                                              # legacy ad-hoc filter
        flip = (p_bert >= 0.5).astype(int) != (p_llama >= 0.5).astype(int)
        return np.where(flip, np.minimum(cB, cL), 0.0)
    raise ValueError(f'unknown policy: {policy}')


# OFFICIAL set: disagreement as JSD & KLD (not DAS/HCD) + uncertainty decomposition + single-model-entropy baseline + random
OFFICIAL_POLICIES = ['jsd', 'kld', 'total_entropy', 'aleatoric', 'bert_entropy', 'random']

# Thesis-close (2026-08-22) routing controls. The Ch8 headline is "epistemic beats a fair
# single-model baseline for REPAIR". `bert_entropy` lands BELOW random there, which reads as a
# broken baseline, so a second, independent single-model control is required: LLaMA-alone entropy.
# If llama_entropy also fails, the win is specifically the DISAGREEMENT between the two models,
# not "having access to LLaMA". Additive only -- OFFICIAL_POLICIES is unchanged on purpose.
ROUTING_CONTROLS = ['llama_entropy']
