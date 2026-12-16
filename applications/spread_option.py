"""Section 7.1: five-dimensional spread option (Table 1).

The call spread of the hybrid paper under bivariate Black-Scholes dynamics. The input is
x = (T, K, s1, s2, c) in [0,1] x [0,50] x [0,0.5]^2 x [-1,1] (maturity, strike, the two volatilities and
their correlation); one evaluation is one simulated discounted payoff. The price f(x) and the noise level
sigma(x) are exact: a closed form in the second Brownian increment and a 2000-node quadrature in the first.
As in the hybrid paper, V_n is spanned by n = 100 random discounted-payoff functions, orthonormalized by a
singular value decomposition on a 2^16-point scrambled Sobol grid; 30 random subspaces, budgets 5e4, 5e5.

Outputs (results/): app_spread_summary.csv (Table 1), raw/app_spread_raw.csv. Run time: about 10 minutes.
"""
import argparse, itertools, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm, qmc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hetsample import out_dir

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument('--reps', type=int, default=30, help='random subspaces (paper: 30)')
ap.add_argument('--skip-validation', action='store_true', help='skip the Monte Carlo check of the exact f and sigma')
args = ap.parse_args()

r, S10, S20 = 0.03, 100.0, 96.0
lo = np.array([0, 0, 0, 0, -1]); hi = np.array([1, 50, .5, .5, 1])


def payoff(X, z1, z2):
    """Discounted payoff g(x; Z) for inputs X (columns T, K, s1, s2, c) and standard normals z1, z2."""
    T, K, s1, s2, rho = X.T
    a = S10 * np.exp(-s1**2 * T / 2 + s1 * np.sqrt(T) * z1)
    b = S20 * np.exp(-s2**2 * T / 2 + s2 * np.sqrt(T) * (rho * z1 + np.sqrt(1 - rho**2) * z2))
    return np.maximum(a - b - K * np.exp(-r * T), 0)


NQ = 2000
zq = norm.ppf((np.arange(NQ) + 0.5) / NQ); wq = np.full(NQ, 1 / NQ)   # quadrature in z1 (robust to the kink)


def exact_moments(X, chunk=2048):
    """Exact f(x) = E g(x; Z) and sigma(x) = sd g(x; Z): closed form given z1, quadrature over z1."""
    F, S = np.empty(len(X)), np.empty(len(X))
    for i0 in range(0, len(X), chunk):
        T, K, s1, s2, rho = [c[:, None] for c in X[i0:i0 + chunk].T]; z = zq[None, :]
        A = S10 * np.exp(-s1**2 * T / 2 + s1 * np.sqrt(T) * z) - K * np.exp(-r * T)
        cc = S20 * np.exp(-s2**2 * T / 2 + s2 * np.sqrt(T) * rho * z)
        s = s2 * np.sqrt(T) * np.sqrt(np.maximum(1 - rho**2, 0))
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            sp = np.maximum(s, 1e-300); d = np.where(A > 0, np.log(np.maximum(A, 1e-300) / cc) / sp, -np.inf)
            pos = (A > 0) & (s > 1e-12)
            m1 = np.where(pos, A * norm.cdf(d) - cc * np.exp(s**2 / 2) * norm.cdf(d - s), 0)
            m2 = np.where(pos, A**2 * norm.cdf(d) - 2 * A * cc * np.exp(s**2 / 2) * norm.cdf(d - s)
                          + cc**2 * np.exp(2 * s**2) * norm.cdf(d - 2 * s), 0)
            deg = s <= 1e-12
            m1 = np.where(deg, np.maximum(A - cc, 0), m1); m2 = np.where(deg, np.maximum(A - cc, 0)**2, m2)
        F[i0:i0 + chunk] = m1 @ wq; S[i0:i0 + chunk] = np.sqrt(np.maximum(m2 @ wq - (m1 @ wq)**2, 0))
    return F, S


if not args.skip_validation:
    rng = np.random.default_rng(3)
    Xt = lo + (hi - lo) * rng.random((6, 5)); Xt[0] = [1, 10, .3, .2, .5]; Xt[1] = [0.5, 0, .4, .4, -0.9]
    f, s = exact_moments(Xt)
    rng = np.random.default_rng(4); N = 4_000_000
    print("Exact f and sigma against 4M-path Monte Carlo:")
    for i in range(6):
        g = payoff(np.repeat(Xt[i:i + 1], N, 0), rng.standard_normal(N), rng.standard_normal(N))
        print(np.round(Xt[i], 3), f"f exact {f[i]:.5f}  MC {g.mean():.5f} ± {g.std()/np.sqrt(N):.5f}"
              f"  z={(g.mean()-f[i])/(g.std()/np.sqrt(N)+1e-30):+.2f} | σ exact {s[i]:.4f} MC {g.std():.4f}")

Q = 2**16
Xu = qmc.Sobol(5, scramble=True, seed=20261215).random(Q); X = lo + (hi - lo) * Xu
t0 = time.time(); F, SIG = exact_moments(X)
print(f"exact f, σ on the grid: {time.time()-t0:.0f}s; mean f {F.mean():.3f}, mean σ {SIG.mean():.3f}, ‖f‖² {np.mean(F**2):.2f}")
# total-degree-3 polynomial features in the scaled input, for the fit of log sigma
Xs = 2 * Xu - 1
mons = [()] + [c for d in (1, 2, 3) for c in itertools.combinations_with_replacement(range(5), d)]
P = np.column_stack([np.prod(Xs[:, list(c)], axis=1) if c else np.ones(Q) for c in mons])
rng = np.random.default_rng(20261215)
n0, reps, budgets = 100, args.reps, [50_000, 500_000]


def obs(idx):  # one fresh noisy payoff per index
    return payoff(X[idx], rng.standard_normal(len(idx)), rng.standard_normal(len(idx)))


def wls(B, y, w): sw = np.sqrt(w); return np.linalg.lstsq(B * sw[:, None], y * sw, rcond=None)[0]
def draw(prob, N): return rng.choice(Q, size=N, p=prob)


rows = []; t0 = time.time()
for rep in range(reps):
    # random subspace: n0 discounted-payoff functions x -> g(x; Z_i), orthonormalized on the grid
    Zb = rng.standard_normal((2, n0))
    Gm = np.column_stack([payoff(X, np.full(Q, Zb[0, i]), np.full(Q, Zb[1, i])) for i in range(n0)])
    Us, sv, _ = np.linalg.svd(Gm, full_matrices=False); keep = sv > 1e-10 * sv[0]
    U = np.sqrt(Q) * Us[:, keep]; n = U.shape[1]; Phi = (U**2).sum(1)
    alpha = U.T @ F / Q; OPT = np.mean(F**2) - alpha @ alpha; E2 = (F - U @ alpha)**2
    Vq = lambda q: np.mean(Phi * (SIG**2 + E2) / q)
    err = lambda a: OPT + np.sum((a - alpha)**2)
    cs = Phi / n
    for L in budgets:
        th = min(.5, 5 * n * np.log(n) / L)
        sq = SIG * np.sqrt(Phi); q_or = th * cs + (1 - th) * sq / np.mean(sq)
        for name, q, weighted in [('ERM (uniform)', np.ones(Q), False), ('Christoffel', cs, True),
                                  ('Noise-aware, true σ', q_or, True)]:
            idx = draw(q / q.sum(), L); y = obs(idx)
            a = wls(U[idx], y, 1 / q[idx] if weighted else np.ones(L))
            rows.append((rep, n, L, name, err(a), OPT + (Vq(q) / L if weighted else np.nan), OPT))
        # sequential design: batches 2/8/30/60 %, log sigma fitted by a cubic to log squared residuals
        Ls = np.diff(np.round(np.cumsum([0, .02, .08, .3, .6]) * L).astype(int))
        I, Y, W = [], [], []; q = cs; pred = 0.0
        for k, Lk in enumerate(Ls):
            idx = draw(q / q.sum(), Lk); I.append(idx); Y.append(obs(idx)); W.append(1 / q[idx]); pred += Lk * Vq(q)
            ii, yy, ww = map(np.concatenate, (I, Y, W)); a = wls(U[ii], yy, ww)
            if k < len(Ls) - 1:
                res = yy - U[ii] @ a
                b = np.linalg.lstsq(P[ii], np.log(res**2 + 1e-12), rcond=None)[0]
                sh = np.exp(np.clip((P @ b + 1.2704) / 2, -30, 10)); s2 = sh * np.sqrt(Phi)
                q = th * cs + (1 - th) * s2 / np.mean(s2)
        rows.append((rep, n, L, 'Sequential, estimated σ', err(a), OPT + pred / L**2, OPT))
        # two-stage designs on m = 5n Christoffel points
        m = 5 * n; idx = draw(cs / cs.sum(), m); w = 1 / cs[idx]; B = U[idx]; s = SIG[idx]
        for name in ['HLS-0', 'HLS-1, true σ', 'HLS-1, pilot σ']:
            if name == 'HLS-0': Li = np.full(m, L // m)
            else:
                if name == 'HLS-1, true σ': sh = s; R0 = 0
                else:
                    R0 = max(2, int(round(.1 * L / m)))
                    pil = obs(np.repeat(idx, R0)).reshape(m, R0); sh = pil.std(1, ddof=1) + 1e-8
                p = w * sh * np.sqrt(Phi[idx]); p /= p.sum(); Li = R0 + np.round(p * (L - R0 * m)).astype(int)
            Li = np.maximum(Li, 1)
            allv = obs(np.repeat(idx, Li)); ybar = np.add.reduceat(allv, np.r_[0, np.cumsum(Li)[:-1]]) / Li
            a = wls(B, ybar, w); rows.append((rep, n, int(Li.sum()), name, err(a), np.nan, OPT))
    if rep % 5 == 4: print(f"subspace {rep+1}/{reps}, n = {n}, {time.time()-t0:.0f}s", flush=True)
df = pd.DataFrame(rows, columns=['rep', 'n_eff', 'L', 'method', 'error', 'pred', 'OPT'])
df.to_csv(out_dir('raw') / 'app_spread_raw.csv', index=False)
df['budget'] = np.where(df.L < 200_000, 50_000, 500_000)
df['excess'] = df.error - df.OPT
SS = df.groupby(['budget', 'method']).agg(mean_error=('error', 'mean'), median_error=('error', 'median'),
        mean_OPT=('OPT', 'mean'), mean_excess=('excess', 'mean')).reset_index()
orc = SS[SS.method == 'Noise-aware, true σ'].set_index('budget')
SS['excess ÷ oracle'] = [e / orc.loc[b, 'mean_excess'] for b, e in zip(SS.budget, SS.mean_excess)]
SS['rel. RMSE'] = np.sqrt(SS.mean_error / np.mean(F**2))

# predicted errors OPT + V(q)/L, averaged over 10 fresh subspaces (Phi = 0 points masked)
rng2 = np.random.default_rng(99); pr = []
for rep in range(10):
    Zb = rng2.standard_normal((2, n0))
    Gm = np.column_stack([payoff(X, np.full(Q, Zb[0, i]), np.full(Q, Zb[1, i])) for i in range(n0)])
    Us, sv, _ = np.linalg.svd(Gm, full_matrices=False); keep = sv > 1e-10 * sv[0]
    U = np.sqrt(Q) * Us[:, keep]; n = U.shape[1]; Phi = (U**2).sum(1)
    alpha = U.T @ F / Q; OPT = np.mean(F**2) - alpha @ alpha; E2 = (F - U @ alpha)**2
    pos = Phi > 0
    Vq = lambda q: np.sum(Phi[pos] * (SIG[pos]**2 + E2[pos]) / q[pos]) / Q
    for L in budgets:
        th = min(.5, 5 * n * np.log(n) / L); cs = Phi / n; sq = SIG * np.sqrt(Phi); q_or = th * cs + (1 - th) * sq / np.mean(sq)
        pr.append((L, 'Christoffel', OPT + Vq(cs) / L)); pr.append((L, 'Noise-aware, true σ', OPT + Vq(q_or) / L))
pr = pd.DataFrame(pr, columns=['budget', 'method', 'mean_pred'])
SS = SS.merge(pr.groupby(['budget', 'method']).mean_pred.mean().reset_index(), on=['budget', 'method'], how='left')
SS['obs/pred'] = SS.mean_error / SS.mean_pred
SS.to_csv(out_dir() / 'app_spread_summary.csv', index=False)
pd.set_option('display.width', 220)
print(SS[['budget', 'method', 'mean_error', 'mean_pred', 'obs/pred', 'excess ÷ oracle', 'rel. RMSE']].to_string(
    index=False, float_format=lambda v: f"{v:.4g}"))
print(f"done in {time.time()-t0:.0f}s")
