"""Figures 1-3 and Table 1 of the paper, from the summary tables in results/.

  Figure 1  figures/fig1_large_opt.png   <- results/sec6_large_opt_summary.csv   (experiments/sec6_large_opt.py)
  Figure 2  figures/fig2_adaptive.png    <- results/sec6_adaptive_excess_ratios.csv (experiments/sec6_unknown_noise.py)
  Figure 3  figures/fig3_heston.png      <- results/app_heston_summary.csv       (applications/heston_study.py)
  Table 1   figures/table1_spread.tex    <- results/app_spread_summary.csv       (applications/spread_option.py)
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hetsample import RESULTS, FIGURES
from hetsample.plotstyle import apply_style, focal_palette, panel_letter, FOCAL, GREY

apply_style(sizes=(9, 8, 7))
FIGURES.mkdir(exist_ok=True)

# ---------------------------------------------------------------- Figure 1
S2 = pd.read_csv(RESULTS / 'sec6_large_opt_summary.csv')
probs = ['P3: kinked f, degree 6', 'P1: smooth f, degree 4', 'P2: smooth f, degree 5']
titles = {'P3: kinked f, degree 6': 'Kinked f, degree 6 (n = 49)',
          'P1: smooth f, degree 4': 'Smooth f, degree 4 (n = 25)',
          'P2: smooth f, degree 5': 'Smooth f, degree 5 (n = 36)'}
show = [('HLS-2', 'HLS-2', 'X'), ('Christoffel', 'Christoffel', 'v'), ('ERM (uniform)', 'Uniform regression', 's'),
        ('HLS-1', 'HLS-1', '^'), ('Bias-aware (oracle)', 'Bias-aware (oracle)', 'P'), ('Noise-aware', 'Noise-aware', 'o')]
cols = focal_palette([s[1] for s in show], focal='Noise-aware')
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
for k, (ax, pr) in enumerate(zip(axes, probs)):
    d0 = S2[S2.problem == pr]
    for (key, lab, mk), c in zip(show, cols):
        d = d0[d0.method == key].sort_values('L'); foc = lab == 'Noise-aware'
        ax.plot(d.L, d['error/OPT'], color=c, marker=mk, ms=4 if foc else 3.2, lw=1.7 if foc else 0.9,
                ls='--' if lab.startswith('Bias') else '-', zorder=3 if foc else 2, label=lab)
    ax.axhline(1, color=GREY, lw=0.8, ls=':', zorder=1)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([1e3, 1e4, 1e5]); ax.set_xticklabels(['1k', '10k', '100k'])
    ax.set_xlabel('Total evaluations L'); ax.set_title(titles[pr], fontsize=8)
    ax.margins(x=0.05); panel_letter(ax, 'abc'[k])
axes[0].set_ylabel('Mean error ÷ OPT')
axes[0].set_ylim(0.7, 400); axes[1].set_ylim(0.7, 2e4); axes[2].set_ylim(10, 4e4)
for ax, ticks in zip(axes, [[1, 10, 100], [1, 10, 100, 1000, 10000], [10, 100, 1000, 10000]]):
    ax.set_yticks(ticks); ax.set_yticklabels([str(t) if t < 1000 else {1000: '1k', 10000: '10k'}[t] for t in ticks])
axes[0].text(3.5e3, 0.80, 'OPT', color=GREY, fontsize=7)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h[::-1], l[::-1], loc='upper center', ncol=6, bbox_to_anchor=(0.5, 1.07), handlelength=1.8, columnspacing=0.9)
fig.tight_layout(w_pad=0.8)
fig.savefig(FIGURES / 'fig1_large_opt.png'); plt.close(fig)

# ---------------------------------------------------------------- Figure 2
T = pd.read_csv(RESULTS / 'sec6_adaptive_excess_ratios.csv'); T = T[T.gamma == 1000]
sett = [('kinked f', 'σ₁ (paper, ≈0 at edges)', 'Kinked f, noise σ₁'), ('kinked f', 'σ₂ (smooth, ≥0.06)', 'Kinked f, noise σ₂'),
        ('smooth f', 'σ₁ (paper, ≈0 at edges)', 'Smooth f, noise σ₁'), ('smooth f', 'σ₂ (smooth, ≥0.06)', 'Smooth f, noise σ₂')]
meths = [('HLS-1, pilot σ', 'HLS-1, pilot σ', 'X'), ('Christoffel', 'Christoffel', 'v'),
         ('Pilot 10% + noise-aware', '10% pilot + one batch', 's'), ('Sequential, 4 batches', 'Sequential, 10% first batch', 'D'),
         ('Pilot 2% + noise-aware', '2% pilot + one batch', '^'), ('Sequential, 2% first batch', 'Sequential, 2% first batch', 'o')]
cols = focal_palette([m[1] for m in meths], focal='Sequential, 2% first batch')
fig, ax = plt.subplots(figsize=(7.2, 2.7))
off = np.linspace(-0.3, 0.3, len(meths))
for k, ((key, lab, mk), c) in enumerate(zip(meths, cols)):
    xs = [T[(T.f == a) & (T.noise == b)][key].values[0] for a, b, _ in sett]
    foc = lab == 'Sequential, 2% first batch'
    ax.scatter(xs, np.arange(len(sett)) + off[k], color=c, marker=mk, s=34 if foc else 22, zorder=3 if foc else 2,
               label=lab, edgecolor='none')
ax.axvline(1, color=GREY, lw=0.8, ls=':', zorder=1)
ax.set_xscale('log'); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xticks([1, 2, 5, 10, 30]); ax.set_xticklabels(['1', '2', '5', '10', '30']); ax.set_xlim(0.85, 45)
ax.set_yticks(range(len(sett))); ax.set_yticklabels([s[2] for s in sett]); ax.invert_yaxis()
ax.set_xlabel('Excess error over OPT ÷ that of the noise-aware design with true σ (lower is better)')
for y in [0.5, 1.5, 2.5]: ax.axhline(y, color='#DDDDDD', lw=0.6, zorder=0)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=3, handletextpad=0.2, columnspacing=1.2, fontsize=7)
fig.tight_layout()
fig.savefig(FIGURES / 'fig2_adaptive.png'); plt.close(fig)

# ---------------------------------------------------------------- Figure 3
SS = pd.read_csv(RESULTS / 'app_heston_summary.csv')
labels = {'Noise-aware, true σ (oracle)': 'Noise-aware, true σ (oracle)',
          'Sequential, estimated σ (ours)': 'Sequential, estimated σ',
          'Christoffel': 'Christoffel',
          'Uniform regression (one inner path per scenario)': 'Uniform regression',
          'HLS-1, true σ': 'HLS-1, true σ', 'HLS-1, pilot σ': 'HLS-1, pilot σ', 'HLS-0': 'HLS-0'}
order = list(labels)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
titles = {'A': 'Hedged book: σ varies 3×', 'B': 'Long-call book: σ varies 100×'}
for ax, P in zip(axes, ['A', 'B']):
    d = SS[SS.P == P]
    for L, mk, off in [(50000, 'o', -0.17), (500000, '^', 0.17)]:
        dd = d[d.L == L].set_index('method').loc[order]
        y = np.arange(len(order)) + off
        cl = [FOCAL if m.startswith('Sequential') else '#333333' for m in order]
        ax.errorbar(dd['total ÷ oracle'], y, xerr=dd['se total ratio'], fmt='none', ecolor='#999999', lw=0.8, zorder=1)
        ax.scatter(dd['total ÷ oracle'], y, marker=mk, s=22, c=cl if mk == 'o' else 'white', edgecolors=cl, linewidths=1.0,
                   zorder=2, label=f'L = {L//1000}k inner paths')
    ax.axvline(1, color='#BBBBBB', lw=0.8, zorder=0)
    ax.set_xlim(0.9, 2.45); ax.set_xticks([1, 1.5, 2])
    ax.set_xlabel('Total error ÷ oracle error')
    ax.set_title(titles[P])
    ax.set_ylim(len(order) - 0.4, -0.6)
axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels([labels[m] for m in order])
for t in axes[0].get_yticklabels():
    if t.get_text().startswith('Sequential'): t.set_color(FOCAL)
axes[1].legend(loc='upper right', frameon=False, handletextpad=0.3)
axes[0].text(0.98, 0.98, '← lower = better', transform=axes[0].transAxes, fontsize=8, color=GREY, ha='right', va='top')
panel_letter(axes[0], 'a', dx=-0.62); panel_letter(axes[1], 'b', dx=-0.06)
fig.tight_layout(w_pad=0.8)
fig.savefig(FIGURES / 'fig3_heston.png'); plt.close(fig)

# ---------------------------------------------------------------- Table 1
SP = pd.read_csv(RESULTS / 'app_spread_summary.csv').set_index(['method', 'budget'])['excess ÷ oracle']
rows = [('Noise-aware, true σ', r'Noise-aware, true $\sigma$ (oracle)'), ('Sequential, estimated σ', r'Sequential, estimated $\sigma$'),
        ('Christoffel', 'Christoffel'), ('ERM (uniform)', 'Uniform regression'), ('HLS-1, true σ', r'HLS-1, true $\sigma$'),
        ('HLS-1, pilot σ', r'HLS-1, pilot $\sigma$'), ('HLS-0', 'HLS-0')]
fmt = lambda v: '1' if abs(v - 1) < 1e-12 else f'{v:.2f}'
lines = [r'\begin{tabular}{lcc}', r'\toprule', r'Design & $L=5\times10^4$ & $L=5\times10^5$\\', r'\midrule']
lines += [f'{tex} & {fmt(SP[(key, 50000)])} & {fmt(SP[(key, 500000)])}\\\\' for key, tex in rows]
lines += [r'\bottomrule', r'\end{tabular}']
(FIGURES / 'table1_spread.tex').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
print('wrote', *sorted(p.name for p in FIGURES.iterdir() if p.suffix in ('.png', '.tex')))
