"""Recompute every main-study number reported in the paper from the released result CSVs
and compare it with the value printed in the manuscript.

usage: python verify_paper_numbers.py [results_dir]      (default: ../results/t5-small)
Exit code 0 when every check passes. Pure pandas/numpy; no GPU or model needed.
"""
import json, os, sys
import numpy as np, pandas as pd

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 't5-small')
m = pd.read_csv(f'{R}/results_main.csv'); h = pd.read_csv(f'{R}/results_history.csv')
ab = pd.read_csv(f'{R}/results_decode_ablation.csv'); lam = pd.read_csv(f'{R}/results_lam.csv')
t = m[m.split == 'test']
NS = {'rest15': 537, 'rest16': 544}
V = ['viol_format', 'viol_schema_category', 'viol_schema_polarity', 'viol_span_aspect',
     'viol_span_opinion', 'viol_consistency_null_opinion', 'viol_duplicate']
fails = n = 0

def check(name, got, want, tol=0.005):
    global fails, n
    n += 1
    ok = abs(float(got) - float(want)) <= tol
    fails += not ok
    if not ok or '-v' in sys.argv:
        print(f"{'ok  ' if ok else 'FAIL'} {name}: computed {float(got):.4f}, paper {want}")

def boot(d, seed=0):
    """Paired bootstrap over seeds: 10,000 resamples of the seed-paired differences."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (10000, len(d)))
    bm = d[idx].mean(1)
    return d.mean(), np.percentile(bm, 2.5), np.percentile(bm, 97.5)

def cell(ds, fr, tm, dm):
    return t[(t.dataset == ds) & (t.fraction == fr) & (t.train_mode == tm) & (t.decode_mode == dm)].set_index('seed').F1

# --- run inventory (Sec. V) ---
check('main evaluations', len(m), 320, 0)
check('trained models', len(m.drop_duplicates(['dataset', 'fraction', 'seed', 'train_mode'])), 80, 0)
check('runs on Tesla T4', (m.device == 'Tesla T4').sum(), 320, 0)

# --- Table II (mean, std) ---
TAB2 = {('rest15', .1): [(0, 0), (0, 0), (0, 0), (0, 0)],
        ('rest15', .25): [(25.20, 2.35), (27.31, 2.74), (25.08, 2.69), (27.59, 2.32)],
        ('rest15', .5): [(31.62, 1.37), (32.04, 1.31), (31.44, 1.78), (32.54, 1.79)],
        ('rest15', 1.): [(36.56, 1.20), (37.26, 1.11), (36.86, 1.88), (37.62, 1.61)],
        ('rest16', .1): [(2.57, 5.76), (4.26, 9.53), (2.83, 6.34), (4.11, 9.19)],
        ('rest16', .25): [(33.15, 2.60), (34.00, 2.33), (34.11, 0.91), (34.69, 1.24)],
        ('rest16', .5): [(42.04, 0.88), (42.19, 0.88), (41.77, 1.18), (42.23, 1.20)],
        ('rest16', 1.): [(46.44, 1.30), (46.72, 1.39), (47.27, 0.77), (47.29, 0.80)]}
ARMS = [('plain', 'free'), ('plain', 'full'), ('ul', 'free'), ('ul', 'full')]
for (ds, fr), vals in TAB2.items():
    for (tm, dm), (mu, sd) in zip(ARMS, vals):
        f = cell(ds, fr, tm, dm)
        check(f'TabII {ds} {fr} {tm}/{dm} mean', f.mean(), mu); check(f'TabII {ds} {fr} {tm}/{dm} std', f.std(), sd)

# --- significance marks: constrained vs free (11 of 14 non-floor cells) and VAT vs plain ---
sig = allpos = 0
for ds in NS:
    for fr in [.1, .25, .5, 1.]:
        for tm in ['plain', 'ul']:
            d = (cell(ds, fr, tm, 'full') - cell(ds, fr, tm, 'free')).values
            _, lo, _ = boot(d)
            if lo > 0:
                sig += 1; allpos += (d > 0).all()
check('significant constrained-decoding cells', sig, 11, 0)
check('significant cells with all 5 seed diffs positive', allpos, 9, 0)
CI = {('rest15', .25, 'plain'): (2.11, 1.62, 2.60), ('rest15', .25, 'ul'): (2.51, 1.84, 3.08),
      ('rest16', 1., 'ul'): (0.02, -0.06, 0.13), ('rest16', .5, 'plain'): (0.15, None, None),
      ('rest16', 1., 'plain'): (0.27, None, None), ('rest15', 1., 'plain'): (0.70, 0.25, 1.31)}
for (ds, fr, tm), want in CI.items():
    got = boot((cell(ds, fr, tm, 'full') - cell(ds, fr, tm, 'free')).values)
    for g, w, k in zip(got, want, ['diff', 'lo', 'hi']):
        if w is not None: check(f'constr-free {ds} {fr} {tm} {k}', g, w)
for (ds, fr, dm), want in {('rest16', 1., 'free'): (0.82, 0.23, 1.44), ('rest16', 1., 'full'): (0.57, 0.04, 1.19)}.items():
    got = boot((cell(ds, fr, 'ul', dm) - cell(ds, fr, 'plain', dm)).values)
    for g, w, k in zip(got, want, ['diff', 'lo', 'hi']): check(f'VAT-plain {ds} {fr} {dm} {k}', g, w)
vat_sig = sum(boot((cell(ds, fr, 'ul', dm) - cell(ds, fr, 'plain', dm)).values)[1] > 0
              for ds in NS for fr in [.1, .25, .5, 1.] for dm in ['free', 'full'])
check('significant VAT cells', vat_sig, 2, 0)

# --- Table I (violations per 100 test sentences, plain training) ---
TAB1 = {'free': {('rest15', .1): [97.4, 1.3, 1.3, .3, 1.0, 0, 0], ('rest15', .25): [3.5, 8.1, 1.3, 3.5, 8.6, .1, 14.0],
                 ('rest15', .5): [1.1, 2.2, .6, 1.8, 6.1, 0, 5.7], ('rest15', 1.): [.7, .7, .4, .7, 3.9, 0, 2.7],
                 ('rest16', .1): [77.2, 10.7, 4.2, 9.5, 6.3, 0, 7.3], ('rest16', .25): [1.4, 2.6, .4, 2.0, 6.7, .1, 12.1],
                 ('rest16', .5): [.3, .7, 0, .4, 4.2, 0, 2.3], ('rest16', 1.): [.1, .4, 0, .7, 4.4, 0, 2.6]},
        'full': {('rest15', .1): [0, 0, 0, 4.0, 4.1, 0, 0], ('rest15', .25): [.4, 0, 0, .1, .7, 0, 16.7],
                 ('rest15', .5): [.2, 0, 0, 0, .9, 0, 6.3], ('rest15', 1.): [0, 0, 0, 0, 1.3, 0, 2.9],
                 ('rest16', .1): [1.1, 0, 0, 3.4, 3.3, 0, 11.6], ('rest16', .25): [.3, 0, 0, .1, 1.0, 0, 13.8],
                 ('rest16', .5): [0, 0, 0, 0, 2.2, 0, 2.6], ('rest16', 1.): [.1, 0, 0, 0, 2.4, 0, 3.1]}}
for dm, rows in TAB1.items():
    g = t[(t.train_mode == 'plain') & (t.decode_mode == dm)].groupby(['dataset', 'fraction'])[V].mean()
    for (ds, fr), want in rows.items():
        for v, w in zip(V, want):
            check(f'TabI {dm} {ds} {fr} {v}', g.loc[(ds, fr), v] / NS[ds] * 100, w, 0.051)
x = t[(t.train_mode == 'plain') & (t.decode_mode == 'free') & (t.fraction == 1.)].groupby('dataset')[V].mean()
share = (x.viol_span_aspect + x.viol_span_opinion) / x.sum(axis=1)
check('span share Rest15 100%', share['rest15'] * 100, 51, 0.5); check('span share Rest16 100%', share['rest16'] * 100, 62, 0.5)
check('free violations / 100 sent, Rest15 100%', x.sum(axis=1)['rest15'] / 537 * 100, 9.2, 0.05)
check('free violations / 100 sent, Rest16 100%', x.sum(axis=1)['rest16'] / 544 * 100, 8.3, 0.05)
r16 = t[(t.dataset == 'rest16') & (t.fraction == .1) & (t.decode_mode == 'full') & (t.train_mode == 'plain')]
check('Rest16 10% residual format flags, max seed', r16.viol_format.max(), 29, 0)
check('Rest16 10% residual format flags, other seeds', r16.viol_format.sum() - r16.viol_format.max(), 0, 0)

# --- ablation (Sec. VI-C) ---
for tm, rows in {'plain': {'schema-only': (36.74, .19, .05, .34), 'span-only': (37.05, .49, .08, .98)},
                 'ul': {'schema-only': (None, .17, .09, .27), 'span-only': (None, .55, .36, .75)}}.items():
    base = cell('rest15', 1., tm, 'free')
    for dm, (mu, d, lo, hi) in rows.items():
        a = ab[(ab.train_mode == tm) & (ab.decode_mode == dm)].set_index('seed').F1
        if mu is not None: check(f'ablation {tm} {dm} mean', a.mean(), mu)
        for g, w, k in zip(boot((a - base).values), (d, lo, hi), ['diff', 'lo', 'hi']):
            check(f'ablation {tm} {dm} {k}', g, w, 0.011)
got = boot((cell('rest15', 1., 'ul', 'full') - cell('rest15', 1., 'ul', 'free')).values)
for g, w, k in zip(got, (.76, .57, .99), ['diff', 'lo', 'hi']): check(f'ablation ul full {k}', g, w, 0.011)

# --- lambda selection (Sec. V-C) ---
sel = lam.groupby('lam').best_dev_f1.mean()
for l, w in [(0.1, 27.56), (0.5, 27.41), (1.0, 25.44)]: check(f'lambda {l} dev F1', sel[l], w)
check('selected lambda', json.load(open(f'{R}/selected_lambda.json'))['lam'], 0.1, 0)

# --- VAT penalty magnitude (Sec. VII-B) ---
hu = h[h.train_mode == 'ul']
check('VAT runs where penalty fired', (hu.groupby(['dataset', 'fraction', 'seed']).ul.max() > 0).sum(), 40, 0)
check('penalty mean', hu.ul.mean(), 0.0054, 0.00005); check('penalty median', hu.ul.median(), 0.0035, 0.00005)
check('penalty max', hu.ul.max(), 0.0508, 0.00005); check('NLL mean (VAT runs)', hu.nll.mean(), 1.52, 0.01)
last = h.groupby(['dataset', 'fraction', 'seed', 'train_mode']).tail(1)
ev = last[(last.dataset == 'rest16') & (last.fraction == 1.)].groupby('train_mode').dev_viol.mean()
check('end-of-training dev violations VAT', ev['ul'], 26.2, 0.05); check('... plain', ev['plain'], 22.8, 0.05)

# --- cost (Sec. VI-D) ---
runs = m.drop_duplicates(['dataset', 'fraction', 'seed', 'train_mode'])
tr, ev_, se, abl = runs.train_seconds.sum() / 3600, m.eval_seconds.sum() / 3600, lam.seconds.sum() / 3600, ab.eval_seconds.sum() / 3600
check('training GPU-h', tr, 7.0, 0.05); check('main evaluation GPU-h', ev_, 5.0, 0.05)
check('lambda selection GPU-h', se, 0.9, 0.05); check('ablation GPU-h', abl, 0.4, 0.05)
check('T5-small total GPU-h', tr + ev_ + se + abl, 13.2, 0.05)
es = t.groupby('decode_mode').eval_seconds.mean()
check('free decode s / test split', es['free'], 60.2, 0.05); check('constrained decode s / test split', es['full'], 90.6, 0.05)

print(f'{n - fails}/{n} checks passed')
sys.exit(1 if fails else 0)
