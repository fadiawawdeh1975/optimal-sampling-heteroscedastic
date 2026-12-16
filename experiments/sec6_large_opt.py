"""Section 6, "Two-stage designs level off above OPT" (Figure 1).

Three problems with noise sigma_1 on [-1,1]^2: smooth f_s in tensor Legendre degree 4 and 5,
kinked f_k in degree 6; m = 3n, budgets L = gamma m, gamma in {10, 30, 100, 300, 1000}, 100 replications.
Designs: uniform regression (unweighted least squares on uniform points), Christoffel, the
noise-aware defensive mixture q_theta, the bias-aware oracle, and HLS-1/HLS-2 with the true sigma.
A second, noiseless study traces the HLS-2 floor to its reweighting.

Outputs (results/): sec6_large_opt_summary.csv (Figure 1), sec6_hls2_noiseless_bias.csv,
raw/sec6_large_opt_raw.csv. Run time: about 18 minutes.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hetsample import out_dir
from hetsample.legendre2d import (V1, basis, wls, composite_gauss, grid_centres, grid_sampler,
                                  f_smooth, f_kink, sigma1 as sig_fun)

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument('--reps', type=int, default=100, help='replications per design and budget (paper: 100)')
ap.add_argument('--diag-draws', type=int, default=20, help='point sets per problem in the noiseless HLS-2 check')
args = ap.parse_args()

# quadrature for alpha*, OPT: composite Gauss-Legendre (40 panels x 20 nodes per dimension) handles the kink
qx, qw = composite_gauss()
QZ1, QZ2 = np.meshgrid(qx, qx, indexing='ij'); QW = np.outer(qw, qw)
G = 1000; c = grid_centres(G)
Z1, Z2 = np.meshgrid(c, c, indexing='ij')
SIG = sig_fun(Z1, Z2); mean = lambda X: X.mean()


def setup(name, f, D):
    n = (D + 1)**2
    Vq = V1(qx, D); F = f(QZ1, QZ2)
    A = Vq.T @ (QW * F) @ Vq                     # coefficient matrix (D+1) x (D+1)
    alpha = A.reshape(-1); OPT = (QW * F**2).sum() - alpha @ alpha
    Vc = V1(c, D); K1 = (Vc**2).sum(1); Phi = np.outer(K1, K1)
    R = f(Z1, Z2) - Vc @ A @ Vc.T
    Isq = mean(SIG * np.sqrt(Phi)); qs = SIG * np.sqrt(Phi) / Isq
    qb = np.sqrt(Phi * (SIG**2 + R**2)); qb = qb / mean(qb)
    return dict(name=name, f=f, D=D, n=n, m=3 * n, A=A, alpha=alpha, OPT=OPT, Phi=Phi, R=R,
                Isq=Isq, qs=qs, qb=qb, cs=Phi / n, uni=np.ones_like(Phi),
                floor_noise=Isq**2, floor_bias=mean(np.sqrt(Phi * (SIG**2 + R**2)))**2)


probs = [setup('P1: smooth f, degree 4', f_smooth, 4),
         setup('P2: smooth f, degree 5', f_smooth, 5),
         setup('P3: kinked f, degree 6', f_kink, 6)]
for P in probs:
    print(f"{P['name']}: n={P['n']} m={P['m']} OPT={P['OPT']:.3e}  noise floor (∫σ√Φ)²={P['floor_noise']:.3f}"
          f"  bias-aware floor (∫√(Φ(σ²+e²)))²={P['floor_bias']:.3f}")

rng = np.random.default_rng(20261215)
make_sampler = lambda dens: grid_sampler(dens, c, rng)
gammas = [10, 30, 100, 300, 1000]; reps = args.reps


def hls2_alloc(Rw, s2, delta, maxiter=300, ftol=1e-12):
    """A-optimal GLS allocation of the hybrid paper: minimise tr(U(p)^-1),
    U(p) = sum_i p_i Rw_i Rw_i^T / s2_i, subject to p >= delta, sum p = 1."""
    m = len(s2); M = Rw / np.sqrt(s2)[:, None]

    def obj(p):
        U = M.T @ (p[:, None] * M); Ui = np.linalg.inv(U)
        return np.trace(Ui), -np.einsum('ij,jk,ik->i', M, Ui @ Ui, M)
    res = minimize(obj, np.full(m, 1 / m), jac=True, method='SLSQP', bounds=[(delta, 1)] * m,
                   constraints=[{'type': 'eq', 'fun': lambda p: p.sum() - 1, 'jac': lambda p: np.ones(m)}],
                   options={'maxiter': maxiter, 'ftol': ftol})
    p = np.maximum(res.x, delta); return p / p.sum(), res.nit, res.fun


rows = []; t0 = time.time(); nits = []
for P in probs:
    D, n, m, f, alpha = P['D'], P['n'], P['m'], P['f'], P['alpha']
    err = lambda a: P['OPT'] + np.sum((a - alpha)**2)
    draw_cs = make_sampler(P['cs']); draw_uni = make_sampler(P['uni'])
    for g in gammas:
        L = g * m; th = min(0.5, 5 * n * np.log(n) / L)
        qn = th * P['cs'] + (1 - th) * P['qs']; qbm = th * P['cs'] + (1 - th) * P['qb']
        samplers = {'ERM (uniform)': (draw_uni, False), 'Christoffel': (draw_cs, True),
                    'Noise-aware': (make_sampler(qn), True), 'Bias-aware (oracle)': (make_sampler(qbm), True)}
        for name, (dr, weighted) in samplers.items():
            for r in range(reps):
                z1, z2, q = dr(L); y = f(z1, z2) + sig_fun(z1, z2) * rng.standard_normal(L)
                a = wls(basis(z1, z2, D), y, 1 / q if weighted else np.ones(L))
                rows.append((P['name'], g, L, name, err(a), L))
    # HLS: one draw of the m points per replication, reused across budgets
    for r in range(reps):
        z1, z2, q = draw_cs(m); w = 1 / q; B = basis(z1, z2, D); s = sig_fun(z1, z2)
        fx = f(z1, z2)
        p1 = w * s * np.sqrt((B**2).sum(1)); p1 /= p1.sum()
        p2, nit, _ = hls2_alloc(B * np.sqrt(w / m)[:, None], w * s**2, 0.01 / m); nits.append(nit)
        for g in gammas:
            L = g * m
            for name, p in [('HLS-1', p1), ('HLS-2', p2)]:
                Li = np.maximum(1, np.round(p * L))
                ybar = fx + s * rng.standard_normal(m) / np.sqrt(Li)
                a = wls(B, ybar, w) if name == 'HLS-1' else wls(B, ybar, Li / s**2)
                rows.append((P['name'], g, L, name, err(a), Li.sum()))
    print(f"{P['name']} done, {time.time()-t0:.0f}s", flush=True)
df = pd.DataFrame(rows, columns=['problem', 'gamma', 'L', 'method', 'error', 'L_used'])
df.to_csv(out_dir('raw') / 'sec6_large_opt_raw.csv', index=False)
print("SLSQP iterations: median", np.median(nits), "max", np.max(nits))


def pred(P, name, L):
    """Prediction OPT + V(q)/L of Theorem 3.1 for the single-stage designs."""
    n = P['n']; th = min(0.5, 5 * n * np.log(n) / L)
    q = {'ERM (uniform)': P['uni'], 'Christoffel': P['cs'],
         'Noise-aware': th * P['cs'] + (1 - th) * P['qs'], 'Bias-aware (oracle)': th * P['cs'] + (1 - th) * P['qb']}.get(name)
    if q is None: return np.nan
    return P['OPT'] + mean(P['Phi'] * (SIG**2 + P['R']**2) / q) / L


S2 = df.groupby(['problem', 'method', 'gamma']).agg(L=('L', 'first'), L_used=('L_used', 'mean'),
        mean_error=('error', 'mean'), median_error=('error', 'median'), sd_error=('error', 'std')).reset_index()
Pd = {P['name']: P for P in probs}
S2['OPT'] = [Pd[p]['OPT'] for p in S2.problem]
S2['pred_error'] = [pred(Pd[p], mt, L) for p, mt, L in zip(S2.problem, S2.method, S2.L)]
S2['obs/pred'] = S2.mean_error / S2.pred_error
S2['error/OPT'] = S2.mean_error / S2.OPT
S2.to_csv(out_dir() / 'sec6_large_opt_summary.csv', index=False)
pd.set_option('display.width', 220)
print(S2[['problem', 'method', 'gamma', 'mean_error', 'error/OPT', 'obs/pred']].to_string(index=False, float_format=lambda v: f"{v:.3g}"))

# noiseless check: bias of the HLS-2 (GLS-weighted) and HLS-1 fits in the limit L -> infinity
rng = np.random.default_rng(7)
out = []
for P in probs:
    D, n, m, f = P['D'], P['n'], P['m'], P['f']
    draw_cs = grid_sampler(P['cs'], c, rng)
    for r in range(args.diag_draws):
        z1, z2, q = draw_cs(m); w = 1 / q; B = basis(z1, z2, D); s = sig_fun(z1, z2); fx = f(z1, z2)
        Jn = (w * s**2).max() / (w * s**2).min()
        for label, sv, it in [('true σ, 300 it', s, 300), ('true σ, 3000 it', s, 3000),
                              ('σ floored at 1% of max, 300 it', np.maximum(s, 0.01 * s.max()), 300)]:
            p2, nit, H = hls2_alloc(B * np.sqrt(w / m)[:, None], w * sv**2, 0.01 / m, it, 1e-14)
            a_bias = wls(B, fx, p2 / sv**2)            # noiseless limit of the GLS fit
            a_hls1 = wls(B, fx, w)                     # noiseless limit of HLS-1
            out.append((P['name'], r, label, nit, Jn, np.sum((a_bias - P['alpha'])**2) / P['OPT'],
                        np.sum((a_hls1 - P['alpha'])**2) / P['OPT']))
dg = pd.DataFrame(out, columns=['problem', 'draw', 'variant', 'nit', 'J_n on X', 'HLS-2 bias/OPT', 'HLS-1 bias/OPT'])
dg = dg.groupby(['problem', 'variant']).agg(nit=('nit', 'median'), Jn=('J_n on X', 'median'),
        hls2_bias_over_OPT=('HLS-2 bias/OPT', 'median'), hls1_bias_over_OPT=('HLS-1 bias/OPT', 'median')).reset_index()
dg.to_csv(out_dir() / 'sec6_hls2_noiseless_bias.csv', index=False)
print(dg.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
print(f"done in {time.time()-t0:.0f}s")
