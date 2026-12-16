"""Section 6, "Lower bounds": Theorem 4.3's Bayes floor and Propositions 4.6/4.7 on random Christoffel point sets.

Part 1 (Theorem 4.3): for 200 random sets of m i.i.d. Christoffel points (n in {25, 36, 49},
m/n in {2, 3, 5, 10}) the Bayes floor eta tr((V_X^T D^-1 V_X)^-1) is computed exactly and compared
with eta n/m; and the bias inflation R(omega)/R* of GLS weights 1/sigma_1^2 is compared with the
Kantorovich bound of Proposition 4.6.
Part 2 (Proposition 4.7): the lower bound tr((I - Delta_S)(A_S^T A_S)^-1 (I - Delta_S)^T), maximized
over the sets S of the k largest u_x, k = n..m, against the actual inflation (m = 3n, 200 draws).
Part 3: the few draws where the double-precision lower bound exceeds the inflation are recomputed
in 50-digit arithmetic (all are rounding; skip with --skip-recheck).

Outputs (results/): sec6_separation_check.csv, sec6_gls_inflation_check.csv,
sec6_propC_lowerbound.csv, sec6_propC_recheck_50digit.csv. Run time: about 8 minutes.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from numpy.polynomial import legendre as Lg
from scipy.linalg import solve_triangular

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hetsample import out_dir
from hetsample.legendre2d import V1, basis, sigma1 as sig_fun

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument('--draws', type=int, default=200, help='random point sets per configuration (paper: 200)')
ap.add_argument('--skip-recheck', action='store_true', help='skip the 50-digit recomputation')
args = ap.parse_args()
t0 = time.time()
pd.set_option('display.width', 220)

# ---------------------------------------------------------------- Part 1
rng = np.random.default_rng(1215)


def christoffel_1d(D, N):
    """Inverse-CDF sampling from the 1-D Christoffel density (the 2-D density is the product)."""
    g = np.linspace(-1, 1, 200001); dens = (V1(g, D)**2).sum(1); cdf = np.cumsum(dens); cdf /= cdf[-1]
    return np.interp(rng.random(N), cdf, g)


rows = []
for D in [4, 5, 6]:
    n = (D + 1)**2
    for ratio in [2, 3, 5, 10]:
        m = ratio * n
        for r in range(args.draws):
            z1, z2 = christoffel_1d(D, m), christoffel_1d(D, m)
            B = basis(z1, z2, D); Phi = (B**2).sum(1); rho = Phi / n

            def risk(om):   # eta-normalised Bayes bias of weighted LS with weights om under the cell prior with density rho
                M = B.T @ (om[:, None] * B); Mi = np.linalg.inv(M); N = B.T @ ((om**2 * rho)[:, None] * B)
                return np.trace(Mi @ N @ Mi)
            opt = risk(1 / rho)                         # = tr((sum v v^T / rho)^-1), the Bayes-optimal weights
            s = sig_fun(z1, z2)
            for lab, om in [('weights 1/σ²', 1 / s**2), ('weights 1/σ², σ floored 1%', 1 / np.maximum(s, .01 * s.max())**2)]:
                kap = (om * rho).max() / (om * rho).min()
                rows.append((D, n, m, ratio, r, opt, lab, risk(om) / opt, (kap + 1)**2 / (4 * kap)))
df = pd.DataFrame(rows, columns=['D', 'n', 'm', 'm/n', 'draw', 'bayes/η', 'weights', 'inflation', 'kantorovich'])
t1 = df.groupby(['n', 'm/n']).agg(bayes_over_eta=('bayes/η', 'median'), min_=('bayes/η', 'min')).reset_index()
t1['n/m'] = 1 / t1['m/n']; t1['bayes/(η n/m)'] = t1.bayes_over_eta / t1['n/m']; t1['min/(η n/m)'] = t1.min_ / t1['n/m']
print("Theorem 4.3: Bayes floor ÷ η on Christoffel points")
print(t1.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
t2 = df[df['m/n'] == 3].groupby(['n', 'weights']).agg(inflation_median=('inflation', 'median'),
        inflation_max=('inflation', 'max'), kantorovich_median=('kantorovich', 'median'),
        violations=('inflation', lambda x: int((x > df.loc[x.index, 'kantorovich'] * (1 + 1e-9)).sum()))).reset_index()
print("\nGLS weights: bias inflation over the optimal weights (m = 3n) and the Kantorovich bound")
print(t2.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
print("min over all draws of (bayes/η) ÷ (n/m):", (df['bayes/η'] / (df.n / df.m)).min())
t1.to_csv(out_dir() / 'sec6_separation_check.csv', index=False)
t2.to_csv(out_dir() / 'sec6_gls_inflation_check.csv', index=False)

# ---------------------------------------------------------------- Part 2
rng = np.random.default_rng(20261215)


def L1(x, K):  # orthonormal Legendre, degrees 0..K
    return np.stack([Lg.legval(x, np.eye(K + 1)[k]) * np.sqrt(2 * k + 1) for k in range(K + 1)], 1)


def sample_chr1(K, N):
    g = np.linspace(-1, 1, 200001); dens = (L1(g, K)**2).sum(1)
    cdf = np.cumsum(dens); cdf /= cdf[-1]; return np.interp(rng.random(N), cdf, g)


def sigma(X, floor=False):
    s = 2 * (1.001 - np.abs(X).max(1))**2
    return np.maximum(s, 0.01 * 2 * 1.001**2) if floor else s     # floor at 1% of max sigma_1


rows = []; Xs = {}
for K in (4, 5, 6):
    n = (K + 1)**2; m = 3 * n
    for draw in range(args.draws):
        X = np.c_[sample_chr1(K, m), sample_chr1(K, m)]; Xs[(n, draw)] = X
        V = np.einsum('xi,xj->xij', L1(X[:, 0], K), L1(X[:, 1], K)).reshape(m, n)
        Phi = (V**2).sum(1); rho = Phi / n                  # least-favourable prior: D = diag(Φ/n)
        A = V / np.sqrt(rho)[:, None]                       # rows a_x with ||a_x||^2 = n
        Rstar = np.trace(np.linalg.inv(A.T @ A))
        for fl in (False, True):
            om = 1 / sigma(X, fl)**2; u = om * rho; u = u / u.max()
            Qm, Rm = np.linalg.qr(np.sqrt(u)[:, None] * A)
            B = solve_triangular(Rm, Qm.T * np.sqrt(u)[None, :])   # alpha_hat - alpha = B xi
            R = np.sum(B**2)
            kap = u.max() / u.min(); kant = (kap + 1)**2 / (4 * kap)
            order = np.argsort(-u); best = 0; bestk = None; bestgeo = None
            for k in range(n, m + 1):
                S = order[:k]; AS = A[S]
                MS = AS.T @ AS
                if np.linalg.cond(MS) > 1e15: continue
                MSi = np.linalg.inv(MS)
                Imd = B[:, S] @ AS                           # = I - Delta_S
                lb = np.trace(Imd @ MSi @ Imd.T)
                if lb > best: best, bestk, bestgeo = lb, k, np.trace(MSi)
            rows.append((n, 'floored σ' if fl else 'true σ', draw, R / Rstar, best / Rstar, kant, bestk,
                         (m / bestk), bestgeo / (n / bestk)))
df = pd.DataFrame(rows, columns=['n', 'sigma', 'draw', 'inflation', 'LB', 'Kantorovich', 'k_best',
                                 'm/k (lost locations)', 'geometry factor'])
df['LB/inflation'] = df.LB / df.inflation
df.to_csv(out_dir() / 'sec6_propC_lowerbound.csv', index=False)
print("\nProposition 4.7: lower bound vs actual inflation (m = 3n)")
print(df.groupby(['sigma', 'n']).agg(inflation_median=('inflation', 'median'), LB_median=('LB', 'median'),
      LB_over_actual_median=('LB/inflation', 'median'), LB_over_actual_min=('LB/inflation', 'min'),
      Kant_median=('Kantorovich', 'median'), k_best_median=('k_best', 'median')).to_string(float_format=lambda v: f"{v:.3g}"))
viol = df[df.LB > df.inflation * (1 + 1e-8)]
print("draws where the double-precision bound exceeds the inflation:", len(viol))

# ---------------------------------------------------------------- Part 3
if not args.skip_recheck and len(viol):
    import mpmath as mp
    mp.mp.dps = 50

    def mpL1(x, K):
        P = [mp.mpf(1), x]
        for k in range(1, K): P.append(((2 * k + 1) * x * P[k] - k * P[k - 1]) / (k + 1))
        return [P[k] * mp.sqrt(2 * k + 1) for k in range(K + 1)]
    out = []
    for _, rrow in viol.iterrows():
        n, d, k = int(rrow.n), int(rrow.draw), int(rrow.k_best); K = int(round(np.sqrt(n))) - 1; X = Xs[(n, d)]; m = len(X)
        Xm = [[mp.mpf(float(a)) for a in row] for row in X]
        A = mp.matrix(m, n); u = []
        for i, (a, b) in enumerate(Xm):
            la, lb = mpL1(a, K), mpL1(b, K); row = [la[p] * lb[q] for p in range(K + 1) for q in range(K + 1)]
            Phi = sum(x**2 for x in row); s = mp.sqrt(n / Phi)
            for j in range(n): A[i, j] = row[j] * s
            sig = 2 * (mp.mpf('1.001') - max(abs(a), abs(b)))**2
            if rrow.sigma == 'floored σ': sig = max(sig, mp.mpf('0.01') * 2 * mp.mpf('1.001')**2)
            u.append((Phi / n) / sig**2)
        umax = max(u); u = [x / umax for x in u]
        UA = mp.matrix(m, n)
        for i in range(m):
            for j in range(n): UA[i, j] = u[i] * A[i, j]
        Gm = A.T * UA; B = (Gm**-1) * UA.T
        R = sum(B[i, j]**2 for i in range(n) for j in range(m))
        Rstar = sum(((A.T * A)**-1)[i, i] for i in range(n))
        order = sorted(range(m), key=lambda i: -u[i])[:k]
        AS = mp.matrix(k, n); BS = mp.matrix(n, k)
        for a_, i in enumerate(order):
            for j in range(n): AS[a_, j] = A[i, j]; BS[j, a_] = B[j, i]
        Imd = BS * AS; LB = sum((Imd * ((AS.T * AS)**-1) * Imd.T)[i, i] for i in range(n))
        out.append((n, rrow.sigma, d, k, float(R / Rstar), float(LB / Rstar), bool(LB <= R), rrow.inflation, rrow.LB))
        print(f"n={n} {rrow.sigma} draw={d} k={k}: 50-digit inflation {float(R/Rstar):.6g}, bound {float(LB/Rstar):.6g},"
              f" bound <= inflation: {LB <= R}  (double: {rrow.inflation:.6g} / {rrow.LB:.6g})", flush=True)
    pd.DataFrame(out, columns=['n', 'sigma', 'draw', 'k', 'inflation_50digit', 'LB_50digit', 'LB<=actual',
                               'inflation_double', 'LB_double']).to_csv(out_dir() / 'sec6_propC_recheck_50digit.csv', index=False)
print(f"done in {time.time()-t0:.0f}s")
