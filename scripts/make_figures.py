"""Regenerate all paper figures from the released result CSVs.
usage: python make_figures.py <results_dir> <out_dir>"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R, OUT = sys.argv[1], sys.argv[2]
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 9, 'axes.titlesize': 9.5, 'axes.labelsize': 9,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#666666',
    'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'xtick.color': '#444444', 'ytick.color': '#444444', 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'legend.frameon': False})
TW, CW = 7.16, 3.5                      # IEEE two-column text and column width, inches
BLUE, ORANGE, INK = '#257de0', '#f47230', '#191919'
NS = {'rest15': 537, 'rest16': 544}
DS = {'rest15': 'Rest15', 'rest16': 'Rest16'}
m = pd.read_csv(f'{R}/results_main.csv'); t = m[m.split == 'test']
h = pd.read_csv(f'{R}/results_history.csv'); ab = pd.read_csv(f'{R}/results_decode_ablation.csv')
lam = float(pd.read_json(f'{R}/selected_lambda.json', typ='series')['lam'])
def save(fig, name):
    fig.savefig(f'{OUT}/{name}.pdf'); fig.savefig(f'{OUT}/{name}.png', dpi=300); plt.close(fig)

# ---- Fig. 1: violation taxonomy, plain training + free decoding -----------
V = ['viol_format', 'viol_schema_category', 'viol_schema_polarity', 'viol_span_aspect',
     'viol_span_opinion', 'viol_consistency_null_opinion', 'viol_duplicate']
VL = ['format', 'schema:\ncategory', 'schema:\npolarity', 'span:\naspect', 'span:\nopinion',
      'null\nopinion', 'duplicate']
FR = [0.1, 0.25, 0.5, 1.0]
SEQ = ['#9dc8f7', '#519ced', '#2370cd', '#0e3d7e']      # one hue, light -> dark = more data
HATCH = ['////', '', '....', '']
pf = t[(t.train_mode == 'plain') & (t.decode_mode == 'free')]
fig, axes = plt.subplots(1, 2, figsize=(TW, 1.95), sharey=True)
x = np.arange(len(V)); w = 0.2
for ax, ds in zip(axes, ['rest15', 'rest16']):
    g = pf[pf.dataset == ds].groupby('fraction')[V].mean() / NS[ds] * 100
    for k, fr in enumerate(FR):
        ax.bar(x + (k - 1.5) * w, g.loc[fr].values, w * 0.92, color=SEQ[k], hatch=HATCH[k],
               edgecolor='white', linewidth=0.4, label=f'{int(fr*100)}% data')
    ax.set_yscale('symlog', linthresh=1); ax.set_ylim(0, 1500)
    ax.set_yticks([0, 1, 10, 100]); ax.set_yticklabels(['0', '1', '10', '100'])
    ax.set_xticks(x); ax.set_xticklabels(VL, fontsize=8); ax.grid(axis='x', visible=False)
    ax.set_title(DS[ds], pad=3)
axes[0].set_ylabel('violations / 100 sent.')
h_, l_ = axes[0].get_legend_handles_labels()
axes[1].legend(h_, l_, loc='upper right', ncol=4, columnspacing=0.9, handlelength=1.6,
               handleheight=0.9, fontsize=8, borderaxespad=0.1)
fig.tight_layout(w_pad=0.8)
save(fig, 'fig_violations')

# ---- Fig. 2: F1 vs fraction, four arms -----------------------------------
ARMS = [('plain', 'free', BLUE, '--', 'o', 'none', 'plain, free dec.'),
        ('plain', 'full', BLUE, '-', 'o', BLUE, 'plain, constrained dec.'),
        ('ul', 'free', ORANGE, '--', 's', 'none', 'VAT, free dec.'),
        ('ul', 'full', ORANGE, '-', 's', ORANGE, 'VAT, constrained dec.')]
fig, axes = plt.subplots(1, 2, figsize=(TW, 1.85))
xs = np.arange(4)
for ax, ds in zip(axes, ['rest15', 'rest16']):
    for k, (tm, dm, c, ls, mk, mf, lab) in enumerate(ARMS):
        g = t[(t.dataset == ds) & (t.train_mode == tm) & (t.decode_mode == dm)].groupby('fraction').F1
        ax.errorbar(xs + (k - 1.5) * 0.05, g.mean().values, yerr=g.std().values, color=c, ls=ls,
                    marker=mk, mfc=mf, mec=c, ms=4.5, lw=1.4, capsize=2, elinewidth=0.8, label=lab)
    ax.set_xticks(xs); ax.set_xticklabels(['10%', '25%', '50%', '100%'])
    ax.set_xlabel('training-data fraction'); ax.set_title(DS[ds])
axes[0].set_ylabel('test quad F1 (%)')
h_, l_ = axes[0].get_legend_handles_labels()
axes[1].legend(h_, l_, loc='lower right', ncol=1, fontsize=8, handlelength=2.4)
fig.tight_layout(w_pad=0.8); save(fig, 'fig_f1_curves')

# ---- Fig. 3: decoding ablation, Rest15 100% -------------------------------
base = t[(t.dataset == 'rest15') & (t.fraction == 1.0)]
COND = [('free', 'free'), ('schema-only', 'schema\nonly'), ('span-only', 'span\nonly'), ('full', 'full\nFSA')]
fig, ax = plt.subplots(figsize=(CW, 1.8))
for k, (tm, c, lab) in enumerate([('plain', BLUE, 'plain training'), ('ul', ORANGE, 'VAT')]):
    mu, sd = [], []
    for dm, _ in COND:
        src = ab if dm in ('schema-only', 'span-only') else base
        f = src[(src.train_mode == tm) & (src.decode_mode == dm)].F1
        mu.append(f.mean()); sd.append(f.std())
    ax.bar(np.arange(4) + (k - 0.5) * 0.36, mu, 0.33, yerr=sd, color=c, capsize=2,
           error_kw={'elinewidth': 0.8, 'ecolor': '#444444'}, label=lab)
ax.set_ylim(34, 41); ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in COND])
ax.set_ylabel('test quad F1 (%)'); ax.set_xlabel('decoding constraints enforced')
ax.grid(axis='x', visible=False); ax.legend(loc='upper left', ncol=2)
fig.tight_layout(); save(fig, 'fig_ablation')

# ---- Fig. 4: training dynamics, Rest16 100% seed 0 ------------------------
r = h[(h.dataset == 'rest16') & (h.fraction == 1.0) & (h.seed == 0)]
p, u = r[r.train_mode == 'plain'], r[r.train_mode == 'ul']
fig, (a1, a2) = plt.subplots(1, 2, figsize=(TW, 1.95))
a1.plot(p.epoch, p.nll, color=BLUE, marker='o', ms=4, lw=1.4, label=r'NLL, plain run')
a1.plot(u.epoch, u.nll, color=ORANGE, marker='s', ms=4, lw=1.4, ls='--', label=r'NLL, VAT run')
a1.plot(u.epoch, u.ul, color=ORANGE, marker='^', ms=4, lw=1.2, ls=':', label=r'$\mathcal{L}_{\mathrm{UL}}$ (raw), VAT run')
a1.plot(u.epoch, lam * u.ul, color='#666666', marker='v', ms=4, lw=1.2, ls='-.',
        label=rf'$\lambda\mathcal{{L}}_{{\mathrm{{UL}}}}$ ($\lambda$={lam:g}), VAT run')
a1.set_yscale('log'); a1.set_ylim(1e-4, 3e3)
a1.set_ylabel('per-epoch mean loss (log)'); a1.set_title('(a) loss terms')
a1.legend(loc='upper center', fontsize=7.8, ncol=2, handlelength=2.2, columnspacing=1.0)
a1.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
for d, c, mk, ls, lab in [(p, BLUE, 'o', '-', 'plain'), (u, ORANGE, 's', '--', 'VAT')]:
    a2.plot(d.epoch, d.dev_f1, color=c, marker=mk, ms=4, lw=1.4, ls=ls, label=lab)
    b = d.loc[d.dev_f1.idxmax()]
    a2.plot(b.epoch, b.dev_f1, marker='*', ms=11, color=c, mec='white', mew=0.6, ls='none')
a2.set_ylabel('dev quad F1 (%)'); a2.set_title('(b) dev quad F1 (free decoding)')
a2.plot([], [], marker='*', ms=9, color='#666666', ls='none', label='best epoch (restored)')
a2.legend(loc='lower right')
for a in (a1, a2):
    a.set_xlabel('epoch'); a.set_xticks(range(0, 10)); a.set_xlim(-0.4, 9.4)
fig.tight_layout(w_pad=2.0); save(fig, 'fig_training')
print('figures written to', OUT)
