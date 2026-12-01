"""Write the training-subset sentence indices used for every (dataset, fraction, seed) cell.
Reproduces subset() from the notebook exactly; all arms of a cell share the same subset.
usage: python export_splits.py [data_dir] [out_dir]"""
import json, os, random, sys
here = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, '..', 'data')
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, '..', 'data', 'splits')
os.makedirs(OUT, exist_ok=True)
for ds in ['rest15', 'rest16']:
    n = sum(1 for l in open(f'{DATA}/{ds}/train.txt', encoding='utf-8') if l.strip())
    out = {}
    for frac in [1.0, 0.5, 0.25, 0.1]:
        for seed in range(5):
            idx = list(range(n))
            if frac < 1.0:
                random.Random(seed).shuffle(idx)
                idx = sorted(idx[:max(16, int(n * frac))])
            out[f'{frac}/{seed}'] = idx
    json.dump(out, open(f'{OUT}/{ds}_train_subsets.json', 'w'))
    print(ds, {k: len(v) for k, v in out.items() if k.endswith('/0')})
