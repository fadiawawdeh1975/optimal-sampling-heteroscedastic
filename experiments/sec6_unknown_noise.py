"""Section 6, "Unknown noise" (Figure 2): designs that estimate sigma.

Two functions (f_s, f_k) and two noise levels (sigma_1, sigma_2) on [-1,1]^2, tensor Legendre degree 6
(n = 49), m = 3n, 50 replications. Designs:
  - Christoffel sampling;
  - pilot + one batch: a Christoffel pilot of 10% (or 2%) of the budget, then one noise-aware batch;
  - sequential: batches 10/20/30/40% (or 2/8/30/60%), re-estimating sigma before each later batch;
  - the noise-aware design with the true sigma (oracle);
  - HLS-1 with sigma estimated from repeats (10% of the budget).
log sigma_hat is a degree-4 tensor polynomial fitted to the logarithms of the squared residuals of all
data so far (+1.2704 = -E log chi^2_1 corrects the bias of the log); every point is weighted by 1/q of the
density it was drawn from.

Outputs (results/): sec6_unknown_noise_summary.csv, sec6_adaptive_excess_ratios.csv (Figure 2),
sec6_unknown_noise_batch_ratio.csv, raw/sec6_unknown_noise_raw.csv. Run time: about 11 minutes.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hetsample import out_dir
from hetsample.legendre2d import V1, basis, wls, composite_gauss, grid_centres, grid_sampler, f_smooth, f_kink, sigma1, sigma2

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument('--reps', type=int, default=50, help='replications (paper: 50)')
args = ap.parse_args()

rng = np.random.default_rng(20261215)
D, Ds = 6, 4; n = (D + 1)**2; m = 3 * n        # approximation degree, degree of the log-sigma fit
fs = {'smooth f': f_smooth, 'kinked f': f_kink}
sigs = {'σ₁ (paper, ≈0 at edges)': sigma1, 'σ₂ (smooth, ≥0.06)': sigma2}
qx, qw = composite_gauss()
QZ1, QZ2 = np.meshgrid(qx, qx, indexing='ij'); QW = np.outer(qw, qw); Vq = V1(qx, D)
G = 1000; c = grid_centres(G); Z1, Z2 = np.meshgrid(c, c, indexing='ij')
Vc, Vc4 = V1(c, D), V1(c, Ds); Phi = np.outer((Vc**2).sum(1), (Vc**2).sum(1)); mean = lambda X: X.mean()
CS = Phi / n
sampler = lambda dens: grid_sampler(dens, c, rng)


def q_theta(sig_grid, th):
    """Defensive mixture theta Phi/n + (1 - theta) sigma sqrt(Phi) / int sigma sqrt(Phi)."""
    s = sig_grid * np.sqrt(Phi); return th * CS + (1 - th) * s / mean(s)


def est_sigma_grid(z1, z2, y, a):
    """sigma_hat on the grid from a degree-Ds fit of log squared residuals."""
    res = y - basis(z1, z2, D) @ a
    b = np.linalg.lstsq(basis(z1, z2, Ds), np.log(res**2 + 1e-300), rcond=None)[0]
    lg = np.clip((Vc4 @ b.reshape(Ds + 1, Ds + 1) @ Vc4.T + 1.2704) / 2, -30, 10)
    return np.exp(lg)


def setting(fname, sname):
    f, sf = fs[fname], sigs[sname]
    F = f(QZ1, QZ2); A = Vq.T @ (QW * F) @ Vq; alpha = A.reshape(-1); OPT = (QW * F**2).sum() - alpha @ alpha
    R = f(Z1, Z2) - Vc @ A @ Vc.T; SIG = sf(Z1, Z2)
    return f, sf, alpha, OPT, R, SIG


draw_cs = sampler(CS)


def run_batches(f, sf, alpha, OPT, R, SIG, L, th, fracs, Vstar=None):
    """Batch-adaptive design; returns (error, prediction OPT + Vbar/L, V(q_last)/V*)."""
    Vtot = lambda q: mean(Phi * (SIG**2 + R**2) / q)
    Ls = np.diff(np.round(np.cumsum([0] + fracs) * L).astype(int))
    Z1s, Z2s, Ys, Ws = [], [], [], []; pred = 0.0; ratio_last = np.nan
    q_cur, draw_cur = CS, draw_cs
    for k, Lk in enumerate(Ls):
        z1, z2, q = draw_cur(Lk); y = f(z1, z2) + sf(z1, z2) * rng.standard_normal(Lk)
        Z1s.append(z1); Z2s.append(z2); Ys.append(y); Ws.append(1 / q)
        Vk = Vtot(q_cur); pred += Lk * Vk
        if Vstar is not None: ratio_last = Vk / Vstar
        if k < len(Ls) - 1:
            zz1, zz2, yy, ww = map(np.concatenate, (Z1s, Z2s, Ys, Ws))
            a = wls(basis(zz1, zz2, D), yy, ww)
            q_cur = q_theta(est_sigma_grid(zz1, zz2, yy, a), th); draw_cur = sampler(q_cur)
    zz1, zz2, yy, ww = map(np.concatenate, (Z1s, Z2s, Ys, Ws))
    a = wls(basis(zz1, zz2, D), yy, ww)
    return OPT + np.sum((a - alpha)**2), OPT + pred / L**2, ratio_last


# ---------------------------------------------------------------- study 1: gamma in {30, 100, 1000}
gammas = [30, 100, 1000]; reps = args.reps; rows = []; t0 = time.time()
for fname in fs:
    for sname in sigs:
        f, sf, alpha, OPT, R, SIG = setting(fname, sname)
        Vtot = lambda q: mean(Phi * (SIG**2 + R**2) / q)
        for g in gammas:
            L = g * m; th = min(.5, 5 * n * np.log(n) / L)
            q_or = q_theta(SIG, th); draw_or = sampler(q_or); Vstar = Vtot(q_or)
            for r in range(reps):
                for name, fr in [('Christoffel', [1.0]), ('Pilot 10% + noise-aware', [.1, .9]),
                                 ('Sequential, 4 batches', [.1, .2, .3, .4])]:
                    e, p, rl = run_batches(f, sf, alpha, OPT, R, SIG, L, th, fr, Vstar)
                    rows.append((fname, sname, g, L, name, e, p, rl))
                z1, z2, q = draw_or(L); y = f(z1, z2) + sf(z1, z2) * rng.standard_normal(L)
                a = wls(basis(z1, z2, D), y, 1 / q)
                rows.append((fname, sname, g, L, 'Noise-aware, true σ', OPT + np.sum((a - alpha)**2), OPT + Vstar / L, 1.0))
                # HLS-1 with sigma estimated from Rp repeats per point (10% of the budget)
                z1, z2, q = draw_cs(m); w = 1 / q; B = basis(z1, z2, D); s = sf(z1, z2)
                Rp = max(2, int(round(.1 * L / m))); shat = s * np.sqrt(rng.chisquare(Rp - 1, m) / (Rp - 1)) + 1e-12
                p = w * shat * np.sqrt((B**2).sum(1)); p /= p.sum()
                Li = Rp + np.round(p * (L - Rp * m)); ybar = f(z1, z2) + s * rng.standard_normal(m) / np.sqrt(Li)
                a = wls(B, ybar, w)
                rows.append((fname, sname, g, L, 'HLS-1, pilot σ', OPT + np.sum((a - alpha)**2), np.nan, np.nan))
        print(f"{fname} / {sname} done, {time.time()-t0:.0f}s", flush=True)
df = pd.DataFrame(rows, columns=['f', 'noise', 'gamma', 'L', 'method', 'error', 'pred', 'V_last/V*'])
S3 = df.groupby(['f', 'noise', 'method', 'gamma']).agg(L=('L', 'first'), mean_error=('error', 'mean'),
        mean_pred=('pred', 'mean'), V_last_ratio=('V_last/V*', 'median')).reset_index()
S3['obs/pred'] = S3.mean_error / S3.mean_pred
ref = S3[S3.method == 'Noise-aware, true σ'].set_index(['f', 'noise', 'gamma']).mean_error
S3['error ÷ oracle'] = [e / ref[(a, b, g)] for a, b, g, e in zip(S3.f, S3.noise, S3.gamma, S3.mean_error)]
S3.to_csv(out_dir() / 'sec6_unknown_noise_batch_ratio.csv', index=False)

# ---------------------------------------------------------------- study 2: small first batches (2%)
rows = []
scheds = {'Pilot 2% + noise-aware': [.02, .98], 'Sequential, 2% first batch': [.02, .08, .3, .6]}
for fname in fs:
    for sname in sigs:
        f, sf, alpha, OPT, R, SIG = setting(fname, sname)
        for g in [100, 1000]:
            L = g * m; th = min(.5, 5 * n * np.log(n) / L)
            for name, fr in scheds.items():
                for r in range(reps):
                    e, p, _ = run_batches(f, sf, alpha, OPT, R, SIG, L, th, fr)
                    rows.append((fname, sname, g, L, name, e, p))
        print(fname, sname, f"{time.time()-t0:.0f}s", flush=True)
d4 = pd.DataFrame(rows, columns=['f', 'noise', 'gamma', 'L', 'method', 'error', 'pred'])
pd.concat([df, d4], ignore_index=True).to_csv(out_dir('raw') / 'sec6_unknown_noise_raw.csv', index=False)
S4 = d4.groupby(['f', 'noise', 'method', 'gamma']).agg(L=('L', 'first'), mean_error=('error', 'mean'),
        mean_pred=('pred', 'mean')).reset_index()
S4['obs/pred'] = S4.mean_error / S4.mean_pred

# ---------------------------------------------------------------- summary
S = pd.concat([S3[['f', 'noise', 'method', 'gamma', 'L', 'mean_error', 'mean_pred', 'obs/pred']], S4], ignore_index=True)
opts = {(fn, sn): setting(fn, sn)[3] for fn in fs for sn in sigs}
S['OPT'] = [opts[(a, b)] for a, b in zip(S.f, S.noise)]
S['excess'] = S.mean_error - S.OPT
orc = S[S.method == 'Noise-aware, true σ'].set_index(['f', 'noise', 'gamma'])
S['excess ÷ oracle excess'] = [e / orc.loc[(a, b, g), 'excess'] for a, b, g, e in zip(S.f, S.noise, S.gamma, S.excess)]
S['pred excess ÷ oracle pred excess'] = [(p - o) / (orc.loc[(a, b, g), 'mean_pred'] - o) if not np.isnan(p) else np.nan
                                          for a, b, g, p, o in zip(S.f, S.noise, S.gamma, S.mean_pred, S.OPT)]
S.to_csv(out_dir() / 'sec6_unknown_noise_summary.csv', index=False)
t = S[S.gamma.isin([100, 1000])].pivot_table(index=['f', 'noise', 'gamma'], columns='method', values='excess ÷ oracle excess')
order = ['Christoffel', 'HLS-1, pilot σ', 'Pilot 10% + noise-aware', 'Sequential, 4 batches',
         'Pilot 2% + noise-aware', 'Sequential, 2% first batch']
t = t[order]; t.to_csv(out_dir() / 'sec6_adaptive_excess_ratios.csv')
pd.set_option('display.width', 250)
print(t.to_string(float_format=lambda v: f"{v:.2f}"))
print("obs/pred range, adaptive designs:", S[S.method != 'HLS-1, pilot σ']['obs/pred'].min(),
      S[S.method != 'HLS-1, pilot σ']['obs/pred'].max())
print(f"done in {time.time()-t0:.0f}s")
