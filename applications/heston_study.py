"""Section 7.2: nested simulation under the Heston model (Figure 3) and the expected-shortfall errors of Section 7.3.

Books A (hedged: per asset long put 90 + call spread 100/120) and B (long calls 100, weights 1, 3, 6).
Approximation space: Hermite polynomials of total degree p in the normal coordinates of the scenario
quantiles, orthonormalized on the 2^16-point grid; p chosen per budget (see heston_reference.py):
A: p = 5 at L = 5e4, p = 6 at L = 5e5; B: p = 4 and p = 5. 15 replications per configuration.
Designs: noise-aware with the true sigma (oracle); sequential with estimated sigma (batches 2/8/30/60 %,
cubic fit of log sigma in z); Christoffel; uniform regression (one inner path per scenario drawn uniformly);
HLS-0, HLS-1 (true sigma) and HLS-1 (pilot sigma) on m = 5n Christoffel points.

Outputs (results/): app_heston_summary.csv (Figure 3), raw/app_heston_raw.csv. Run time: about 15 minutes.
"""
import argparse, itertools, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hetsample import out_dir
from hetsample.heston import PORT, simulate_book, load_grid, hermite_basis

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument('--reps', type=int, default=15, help='replications per configuration (paper: 15)')
args = ap.parse_args()

D = load_grid()
Xu = D['Xu']; Q = len(Xu); S = list(D['S']); V = list(D['V'])
Z = norm.ppf(Xu)
mons = [()] + [c for d in (1, 2, 3) for c in itertools.combinations_with_replacement(range(6), d)]
Pf = np.column_stack([np.prod(Z[:, list(c)], axis=1) if c else np.ones(Q) for c in mons])   # cubic features for log sigma
CONF = [('A', 50_000, 5), ('A', 500_000, 6), ('B', 50_000, 4), ('B', 500_000, 5)]
rng = np.random.default_rng(20261217)
sim_idx = lambda idx, port: simulate_book(S, V, idx, port, rng)
def draw(q, N): return rng.choice(Q, size=N, p=q / q.sum())
def es99(f): loss = -f; k = int(np.ceil(0.01 * Q)); return np.sort(loss)[-k:].mean()


reps = args.reps; rows = []; t0 = time.time(); Ucache = {}
cols = ['P', 'deg', 'n', 'rep', 'L', 'method', 'error', 'pred', 'OPT', 'ES_relerr', 'L_used', 'sigma_fit_s']
for P, L, deg in CONF:
    port = PORT[P]; F = D['F' + P]; SIG = np.sqrt(np.maximum(D['V' + P], 0))
    if deg not in Ucache: Ucache = {deg: hermite_basis(Xu, deg)}
    U = Ucache[deg]; n = U.shape[1]; Phi = (U**2).sum(1); cs = Phi / n

    def fit_counts(idx, y, w):
        """Weighted least squares on the grid, with repeated scenarios aggregated."""
        cw = np.bincount(idx, weights=w, minlength=Q); sy = np.bincount(idx, weights=w * y, minlength=Q)
        return np.linalg.solve((U * cw[:, None]).T @ U, U.T @ sy)
    alpha = U.T @ F / Q; OPT = np.mean(F**2) - alpha @ alpha; E2 = (F - U @ alpha)**2
    ES_true = es99(F); ES_scale = F.mean() + ES_true
    Vq = lambda q: np.mean(Phi * (SIG**2 + E2) / (q / np.mean(q)))
    err = lambda a: OPT + np.sum((a - alpha)**2)
    th = min(.5, 5 * n * np.log(n) / L); sq = SIG * np.sqrt(Phi); q_or = th * cs + (1 - th) * sq / np.mean(sq)
    print(f"{P} L={L} degree={deg} n={n}: OPT={OPT:.4g}, θ={th:.3f}, predicted oracle excess {Vq(q_or)/L:.4g}", flush=True)
    for rep in range(reps):
        def rec(name, a, pred, Ltot, extra=0.0):
            fh = U @ a
            rows.append((P, deg, n, rep, L, name, err(a), pred, OPT, abs(es99(fh) - ES_true) / ES_scale, Ltot, extra))
        for name, q, wtd in [('Uniform regression (one inner path per scenario)', np.ones(Q), False),
                             ('Christoffel', cs, True), ('Noise-aware, true σ (oracle)', q_or, True)]:
            idx = draw(q, L); y = sim_idx(idx, port)
            a = fit_counts(idx, y, (np.mean(q) / q[idx]) if wtd else np.ones(L))
            rec(name, a, OPT + (Vq(q) if wtd else np.mean(Phi * (SIG**2 + E2))) / L, L)
        # sequential design with estimated sigma
        Ls = np.diff(np.round(np.cumsum([0, .02, .08, .3, .6]) * L).astype(int))
        I_, Y_, W_ = [], [], []; q = cs.copy(); pred = 0.0; tfit = 0.0
        for k, Lk in enumerate(Ls):
            idx = draw(q, Lk); I_.append(idx); Y_.append(sim_idx(idx, port)); W_.append(np.mean(q) / q[idx]); pred += Lk * Vq(q)
            ii, yy, ww = map(np.concatenate, (I_, Y_, W_)); a = fit_counts(ii, yy, ww)
            if k < len(Ls) - 1:
                t1 = time.time()
                lr = np.log((yy - (U @ a)[ii])**2 + 1e-12)
                cnt = np.bincount(ii, minlength=Q).astype(float); slr = np.bincount(ii, weights=lr, minlength=Q)
                b = np.linalg.lstsq((Pf * cnt[:, None]).T @ Pf, Pf.T @ slr, rcond=None)[0]
                sh = np.exp(np.clip((Pf @ b + 1.2704) / 2, -30, 10)); s2 = sh * np.sqrt(Phi)
                q = th * cs + (1 - th) * s2 / np.mean(s2); tfit += time.time() - t1
        rec('Sequential, estimated σ (ours)', a, OPT + pred / L**2, L, tfit)
        # two-stage designs on m = 5n Christoffel points
        m = 5 * n; idx = draw(cs, m); w = np.mean(cs) / cs[idx]; s = SIG[idx]
        for name in ['HLS-0', 'HLS-1, true σ', 'HLS-1, pilot σ']:
            R0 = 0
            if name == 'HLS-0': Li = np.full(m, L // m)
            else:
                if name == 'HLS-1, true σ': sh = s
                else:
                    R0 = max(2, int(round(.1 * L / m)))
                    sh = sim_idx(np.repeat(idx, R0), port).reshape(m, R0).std(1, ddof=1) + 1e-8
                p = w * sh * np.sqrt(Phi[idx]); p /= p.sum(); Li = R0 + np.round(p * (L - R0 * m)).astype(int)
            Li = np.maximum(Li, 1)
            allv = sim_idx(np.repeat(idx, Li), port); ybar = np.add.reduceat(allv, np.r_[0, np.cumsum(Li)[:-1]]) / Li
            a = np.linalg.solve((U[idx] * w[:, None]).T @ U[idx], U[idx].T @ (w * ybar))
            rec(name, a, np.nan, int(Li.sum()))
        if rep % 5 == 4: print(f"  rep {rep+1}/{reps}, {time.time()-t0:.0f}s", flush=True)
df = pd.DataFrame(rows, columns=cols)
df.to_csv(out_dir('raw') / 'app_heston_raw.csv', index=False)

# summary: total and excess error relative to the oracle, with standard errors; ES error in %
df['excess'] = df.error - df.OPT
g = df.groupby(['P', 'L', 'method'])
SS = g.agg(deg=('deg', 'first'), n=('n', 'first'), OPT=('OPT', 'mean'), mean_error=('error', 'mean'), sd_error=('error', 'std'),
           mean_excess=('excess', 'mean'), sd_excess=('excess', 'std'), mean_pred=('pred', 'mean'),
           ES_err_pct=('ES_relerr', lambda x: 100 * np.sqrt(np.mean(x**2))), sigma_fit_s=('sigma_fit_s', 'mean')).reset_index()
SS['obs/pred'] = SS.mean_error / SS.mean_pred
orc = SS[SS.method.str.startswith('Noise-aware')].set_index(['P', 'L'])
SS['excess ÷ oracle'] = [e / orc.loc[(p, l), 'mean_excess'] for p, l, e in zip(SS.P, SS.L, SS.mean_excess)]
SS['se ratio'] = SS.sd_excess / np.sqrt(reps) / [orc.loc[(p, l), 'mean_excess'] for p, l in zip(SS.P, SS.L)]
SS['total ÷ oracle'] = [e / orc.loc[(p, l), 'mean_error'] for p, l, e in zip(SS.P, SS.L, SS.mean_error)]
SS['se total ratio'] = SS.sd_error / np.sqrt(reps) / [orc.loc[(p, l), 'mean_error'] for p, l in zip(SS.P, SS.L)]
order = ['Noise-aware, true σ (oracle)', 'Sequential, estimated σ (ours)', 'Christoffel',
         'Uniform regression (one inner path per scenario)', 'HLS-1, true σ', 'HLS-1, pilot σ', 'HLS-0']
SS['o'] = SS.method.map(order.index); SS = SS.sort_values(['P', 'L', 'o']).drop(columns='o')
SS.to_csv(out_dir() / 'app_heston_summary.csv', index=False)
pd.set_option('display.width', 250)
print(SS[['P', 'L', 'deg', 'n', 'method', 'OPT', 'mean_error', 'total ÷ oracle', 'excess ÷ oracle', 'se ratio', 'obs/pred',
          'ES_err_pct', 'sigma_fit_s']].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
print(f"done in {time.time()-t0:.0f}s")
