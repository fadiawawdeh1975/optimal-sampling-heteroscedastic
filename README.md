# Optimal sampling for least-squares approximation under heteroscedastic noise

Code and results for the paper

> F. Awawdeh, *Optimal sampling for least-squares approximation under heteroscedastic noise*,
> submitted to the SIAM/ASA Journal on Uncertainty Quantification, 2026.

The scripts reproduce every number, table and figure in Sections 6 and 7 of the paper: the numerical
checks of the theory (error constants, lower bounds, the boundary-layer lemma, designs with an unknown
noise level) and the two applications (a five-dimensional spread option and a six-dimensional Heston
nested simulation, both with exact reference values).

## Installation

Python 3.10 or later with NumPy, SciPy, pandas, Matplotlib and mpmath:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the versions used for the paper (Python 3.13). Every script fixes its random
seeds, so with these versions the results in `results/` are reproduced exactly; other versions may
change the random streams and hence the last digits.

## Reproducing the paper

```bash
bash run_all.sh            # everything, about 1.5 hours on a two-core machine
```

or run single scripts from the repository root, for example

```bash
python3 experiments/sec6_unknown_noise.py
python3 figures/make_figures.py
```

Each script prints its main table and writes summary tables to `results/` and per-replication tables to
`results/raw/`. Simulation scripts take `--reps` (or `--draws`) to run a smaller study for testing;
`python3 <script> --help` lists the options.

| Paper | Script | Output in `results/` | Time |
|---|---|---|---|
| §6, "The error constants are predicted accurately" | `experiments/sec6_constants.py` | `sec6_constants_summary.csv`, `sec6_hls_conditional_check.csv` | 5 min |
| §6, "Two-stage designs level off above OPT"; **Figure 1** | `experiments/sec6_large_opt.py` | `sec6_large_opt_summary.csv`, `sec6_hls2_noiseless_bias.csv` | 18 min |
| §6, "Lower bounds" (Theorem 4.3, Propositions 4.6 and 4.7) | `experiments/sec6_lower_bounds.py` | `sec6_separation_check.csv`, `sec6_gls_inflation_check.csv`, `sec6_propC_lowerbound.csv`, `sec6_propC_recheck_50digit.csv` | 8 min |
| §6, "Unknown noise"; **Figure 2** | `experiments/sec6_unknown_noise.py` | `sec6_adaptive_excess_ratios.csv`, `sec6_unknown_noise_summary.csv`, `sec6_unknown_noise_batch_ratio.csv` | 11 min |
| Lemma 4.8 (boundary-layer Gram matrix), 80-digit checks | `experiments/lemma_boundary_layer.py` | `lemma_boundary_layer.csv` | 15 s |
| §7.1, spread option; **Table 1** | `applications/spread_option.py` | `app_spread_summary.csv` | 10 min |
| §7.2, exact Heston reference values and choice of degree | `applications/heston_reference.py` | `app_heston_degree_selection.csv` | 5 min |
| §7.2, Heston nested simulation; **Figure 3**; §7.3 ES errors | `applications/heston_study.py` | `app_heston_summary.csv` | 15–25 min |
| §7.3, tail risk: projection bias and sampling error of the ES | `applications/heston_tail_risk.py` | `app_heston_tail_risk.csv` | 30 s |
| Figures 1–3, Table 1 | `figures/make_figures.py` | `figures/fig1_large_opt.png`, `fig2_adaptive.png`, `fig3_heston.png`, `table1_spread.tex` | 5 s |

`figures/make_figures.py` reads only the summary tables, so the figures can be redrawn without rerunning
the simulations. The Heston scripts compute the exact reference values on a 2^16-point scenario grid once
(about 30 s) and cache them in `results/cache/`. Times are indicative and depend on the machine.

The tables in `results/` and the figures in `figures/` were produced by these scripts and agree with the
paper: every summary table to within 3e-12 relative difference (rounding in CSV files), and the three
figures pixel for pixel. The one exception is the column `sigma_fit_s` of `app_heston_summary.csv`, the
wall-clock time spent fitting the noise level, which depends on the machine and its load.

## Repository layout

```
hetsample/            shared code
  legendre2d.py       tensor Legendre spaces, weighted least squares, grid samplers, test problems of §6
  heston.py           Heston model: Fourier reference values, exact inner simulation, polynomial spaces
  plotstyle.py        Matplotlib settings of the figures
experiments/          Section 6 and Lemma 4.8
applications/         Section 7
figures/              Figures 1-3 and Table 1
results/              summary tables; raw/ holds every replication
```

## Names in the code and in the paper

| Code | Paper |
|---|---|
| `Noise-aware` | defensive mixture q_θ = θΦ/n + (1−θ)σ√Φ / ∫σ√Φ, with θ = min(1/2, 5 n log n / L) |
| `Bias-aware (oracle)` | the same with √(Φ(σ² + e²)) in place of σ√Φ |
| `ERM (uniform)` | uniform regression: unweighted least squares on uniformly drawn points |
| `HLS-0`, `HLS-1`, `HLS-2` | two-stage designs of Adcock, Hientzsch, Narayan and Xu: even, ∝ wσ√Φ, and A-optimal GLS allocation of repeats on m Christoffel points |
| `Pilot 10% + noise-aware`, `Sequential, 4 batches` | "10% pilot + one batch", "Sequential, 10% first batch" (Figure 2) |
| `σ₁ (paper, ≈0 at edges)`, `σ₂ (smooth, ≥0.06)` | σ₁(x) = 2(1.001 − ‖x‖∞)², σ₂(x) = 0.2 e^{1.2x₁}(1 + x₂²) |
| `P1`, `P2`, `P3` | smooth f_s in degree 4 and 5, kinked f_k in degree 6 (Figure 1) |
| books `A`, `B` | hedged book and long-call book of §7.2 |

## License

MIT; see `LICENSE`. If you use this code, please cite the paper (see `CITATION.cff`).
