#!/usr/bin/env python3
"""Turn the selection-audit runs into the two numbers Dan asked for.

  (1) teacher accuracy on ACQUIRED examples, per acquisition rule
      -> compare against teacher accuracy on the PSEUDO-LABELED set (93/76/65)
  (2) share of purchases that OVERRODE A WRONG pseudo-label
      -> this is the literal "purchased labels correct teacher errors" claim

If jsd targets teacher errors, its acquired examples should have LOWER teacher
accuracy than random's, and a HIGHER share of wrong-pseudo overrides.

    python3 src/6_analysis/selection_audit.py
    python3 src/6_analysis/selection_audit.py --out-dir <dir> --budget 2000
"""
import json, glob, os, argparse, collections, statistics as st

ap = argparse.ArgumentParser()
ap.add_argument('--out-dir', default='results/selection_audit/llama3raw')
ap.add_argument('--budget', type=int, default=0, help='0 = all rounds pooled; else only up to this n_gold')
a = ap.parse_args()

files = sorted(glob.glob(os.path.join(a.out_dir, '*_s4*.json')))
if not files:
    raise SystemExit(f"no result files under {a.out_dir} - has the job run?")

rows = collections.defaultdict(lambda: collections.defaultdict(list))
for f in files:
    d = json.load(open(f))
    pair = d.get('pair', os.path.basename(f))
    for arm, rec in (d.get('hybrid') or {}).items():
        for r in rec.get('phase2', []):
            if 'teacher_acc_on_pick' not in r:
                continue
            if a.budget and r.get('n_gold', 0) > a.budget:
                continue
            npick = len(r.get('pick_idx', []))
            rows[(pair, rec['al'])]['tacc'].append((r['teacher_acc_on_pick'], npick))
            rows[(pair, rec['al'])]['had'].append(r.get('n_pick_with_pseudo', 0))
            rows[(pair, rec['al'])]['wrong'].append(r.get('n_pick_pseudo_wrong', 0))
            rows[(pair, rec['al'])]['n'].append(npick)

if not rows:
    raise SystemExit("files found but no 'teacher_acc_on_pick' - the driver was not patched when it ran")

def wmean(pairs):
    num = sum(v * n for v, n in pairs); den = sum(n for _, n in pairs)
    return num / den if den else float('nan')

print(f"\nSELECTION AUDIT  ({a.out_dir}" + (f", budgets <= {a.budget}" if a.budget else ", all budgets") + ")\n")
hdr = f"  {'pair':26s} {'rule':8s} {'bought':>7s} {'teacher acc':>12s} {'had pseudo':>11s} {'overrode wrong':>15s}"
print(hdr); print("  " + "-" * (len(hdr) - 2))
for (pair, rule) in sorted(rows):
    d = rows[(pair, rule)]
    n = sum(d['n']); had = sum(d['had']); wrong = sum(d['wrong'])
    print(f"  {pair:26s} {rule:8s} {n:7d} {wmean(d['tacc'])*100:11.1f}% "
          f"{(had/n*100 if n else 0):10.1f}% {(wrong/n*100 if n else 0):14.1f}%")

print("\n  pooled over pairs:")
byrule = collections.defaultdict(lambda: collections.defaultdict(list))
for (pair, rule), d in rows.items():
    for k in ('tacc', 'had', 'wrong', 'n'):
        byrule[rule][k].extend(d[k])
for rule in sorted(byrule):
    d = byrule[rule]; n = sum(d['n']); had = sum(d['had']); wrong = sum(d['wrong'])
    print(f"    {rule:8s} bought={n:6d}  teacher acc={wmean(d['tacc'])*100:.1f}%  "
          f"had pseudo={had/n*100:.1f}%  overrode a WRONG pseudo-label={wrong/n*100:.1f}%")
print("\n  Reference (no run needed): teacher accuracy on the KEPT/pseudo-labeled set is")
print("  93% Davidson, 76% HatEval, 65% HateXplain; below the tau=0.85 filter, 66/56/46%.\n")
