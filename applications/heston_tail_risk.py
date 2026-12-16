"""Section 7.3: why the 99% expected-shortfall error is not controlled by an L^2 design.

To first order the ES error is the mean fit error over the tail set T (worst 1% of scenarios). It splits into
a projection bias |mean_T (f - P_V f)|, the same for every design, and a sampling term with variance
L^-1 int g_V^2 (sigma^2 + e^2)/q dmu, where g_V is the projection of 1_T/mu(T) onto V. The script reports both
(in % of the ES), for Christoffel sampling, the paper's L^2 design and the goal-oriented density
proportional to |g_V| sqrt(sigma^2 + e^2) (same defensive floor).

Output (results/): app_heston_tail_risk.csv. Run time: about 30 seconds.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hetsample import out_dir
from hetsample.heston import load_grid, hermite_basis

D = load_grid()
Xu = D['Xu']; Q = len(Xu)
k = int(np.ceil(0.01 * Q))
rows = []
for P, L, deg in [('A', 50_000, 5), ('A', 500_000, 6), ('B', 50_000, 4), ('B', 500_000, 5)]:
    U = hermite_basis(Xu, deg); n = U.shape[1]; Phi = (U**2).sum(1)
    F = D['F' + P]; SIG = np.sqrt(np.maximum(D['V' + P], 0))
    al = U.T @ F / Q; fV = U @ al; e = F - fV
    T = np.argsort(F)[:k]                          # worst 1% scenarios (lowest value = largest loss)
    scale = F.mean() + (-np.sort(F)[:k]).mean()    # ES of the loss (mean - value)
    bias = abs(e[T].mean()) / scale * 100          # design-independent projection bias of the tail mean
    g = np.zeros(Q); g[T] = Q / k                  # tail-mean functional: l(f) = <g, f>_mu
    gV = U @ (U.T @ g / Q)                         # its projection onto V
    s2 = SIG**2 + e**2
    th = min(.5, 5 * n * np.log(n) / L)
    q_l2 = th * Phi / n + (1 - th) * SIG * np.sqrt(Phi) / np.mean(SIG * np.sqrt(Phi))     # the paper's L2 design
    var = lambda q: np.mean(gV**2 * s2 / q) / L
    q_go = np.abs(gV) * np.sqrt(s2); q_go = th * Phi / n + (1 - th) * q_go / np.mean(q_go)  # goal-oriented, same floor
    sd_l2, sd_go, sd_cs = [np.sqrt(var(q)) / scale * 100 for q in (q_l2, q_go, Phi / n)]
    rows.append((P, L, n, bias, sd_cs, sd_l2, sd_go, var(q_l2) / var(q_go), np.mean(gV**2) / np.mean(g**2)))
df = pd.DataFrame(rows, columns=['book', 'L', 'n', 'projection bias % of ES', 'sampling sd % (Christoffel)',
                                 'sampling sd % (L2 design)', 'sampling sd % (goal-oriented)',
                                 'variance ratio L2/goal-oriented', '||g_V||^2/||g||^2'])
df.to_csv(out_dir() / 'app_heston_tail_risk.csv', index=False)
pd.set_option('display.width', 250)
print(df.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
