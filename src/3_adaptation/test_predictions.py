"""Night-25 · shared test-prediction saver (for task 2b bootstrap CIs).

Saves one compressed NPZ per (pair, seed) under {out_dir}/preds/, accumulating one probability
vector per cell key plus the shared y_true. Restart-safe: loads any existing file, adds/overwrites
the key, writes atomically. Opt-in — only called when a script is run with --save-preds.

Cell keys are stored prefixed with 'key__' and sanitized to [0-9A-Za-z_]; the analysis side
re-applies the same sanitization to match a JSON cell key to its saved probabilities.
"""
import os, re
import numpy as np


def safe_key(cell_key):
    return 'key__' + re.sub(r'[^0-9A-Za-z_]', '_', str(cell_key))


def save_test_preds(out_dir, pair, seed, cell_key, y_true, p_pred):
    d = os.path.join(out_dir, 'preds')
    os.makedirs(d, exist_ok=True)
    f = os.path.join(d, f'{pair}_s{seed}.npz')
    data = {}
    if os.path.exists(f):
        try:
            with np.load(f) as z:
                data = {k: z[k] for k in z.files}
        except Exception:
            data = {}
    data['y_true'] = np.asarray(y_true, dtype=np.int8)
    data[safe_key(cell_key)] = np.asarray(p_pred, dtype=np.float32)
    tmp = f + '.tmp.npz'
    np.savez_compressed(tmp, **data)
    os.replace(tmp, f)
