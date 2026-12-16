"""Section 6, "The error constants are predicted accurately".

Smooth test function f_s, noise sigma_1, tensor Legendre degree 6 (n = 49), m = 3n.
Single-stage designs (uniform regression, Christoffel, pure density q_sigma, defensive mixtures)
and two-stage designs HLS-0/HLS-1 (true sigma), budgets L = gamma m, 100 replications.
The mean error is compared with the prediction OPT + V(q)/L of Theorem 3.1, and the exact
error of HLS-0/HLS-1 conditional on the m points is compared with the simulation.

Outputs (results/): sec6_constants_summary.csv, sec6_hls_conditional_check.csv, raw/sec6_constants_raw.csv
Run time: about 5 minutes.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from numpy.polynomial import legendre as Lg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hetsample import out_dir
from hetsample.legendre2d import V1 as V1d, basis as basisd, wls, f_smooth as f_fun, sigma1 as sig_fun, grid_centres

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument('--reps', type=int, default=100, help='replications per design and budget (paper: 100)')
args = ap.parse_args()

D = 6; n = (D + 1)**2; m = 3 * n
rng = np.random.default_rng(20261212)
V1 = lambda x: V1d(x, D)
basis = lambda z1, z2: basisd(z1, z2, D)

# exact projection coefficients alpha* and OPT by Gauss-Legendre quadrature (f_s is separable)
gx, gw = Lg.leggauss(80); gw = gw / 2
A = np.outer(gw * gx**2 * np.exp(gx) @ V1(gx), gw * gx * np.exp(gx) @ V1(gx))
alpha_star = A.reshape(-1)
normf2 = (gw @ (gx**4 * np.exp(2 * gx))) * (gw @ (gx**2 * np.exp(2 * gx)))
OPT = normf2 - alpha_star @ alpha_star

# fine grid for piecewise-constant sampling densities (w.r.t. mu)
G = 1000; c = grid_centres(G)
Vc = V1(c); K1 = (Vc**2).sum(1)
Phi = np.outer(K1, K1)                       # Christoffel function on the grid
Z1, Z2 = np.meshgrid(c, c, indexing='ij')
SIG = sig_fun(Z1, Z2)
R = f_fun(Z1, Z2) - Vc @ A @ Vc.T            # e = f - f*
mean = lambda X: X.mean()                    # integral w.r.t. mu
dens = {'CS (Christoffel)': Phi / n,
        'NA-pure (σ√Φ)': SIG * np.sqrt(Phi),
        'NA-mix (½Φ/n+½σ√Φ)': None,
        'ERM (uniform)': np.ones_like(Phi)}
dens['NA-pure (σ√Φ)'] /= mean(dens['NA-pure (σ√Φ)'])
dens['NA-mix (½Φ/n+½σ√Φ)'] = 0.5 * Phi / n + 0.5 * dens['NA-pure (σ√Φ)']
for k in dens: dens[k] = dens[k] / mean(dens[k])
cdfs = {k: np.cumsum(v.ravel()) / v.sum() for k, v in dens.items()}


def draw(k, N):
    idx = np.minimum(np.searchsorted(cdfs[k], rng.random(N)), G * G - 1)
    i, j = np.divmod(idx, G)
    z1 = c[i] + (rng.random(N) - 0.5) * 2 / G; z2 = c[j] + (rng.random(N) - 0.5) * 2 / G
    return z1, z2, dens[k].ravel()[idx]


# theory constants
I_sig2 = mean(SIG**2)
I_sqrt = mean(SIG * np.sqrt(Phi))                                          # ∫σ√Φ dμ
pred_ss = {k: mean(Phi * (SIG**2 + R**2) / v) for k, v in dens.items()}    # V(q), error = OPT + V(q)/L
kappa = {k: (Phi / v).max() for k, v in dens.items()}
print(f"n={n} m={m} OPT={OPT:.3e}  noise floor (∫σ√Φ)² = {I_sqrt**2:.4f}  n∫σ² = {n*I_sig2:.4f}")
for k in dens: print(f"  {k:24s} κ = sup Φ/q = {kappa[k]:10.1f}   V(q) = {pred_ss[k]:.4f}")


def run_single(k, L):
    z1, z2, q = draw(k, L)
    y = f_fun(z1, z2) + sig_fun(z1, z2) * rng.standard_normal(L)
    w = np.ones(L) if k.startswith('ERM') else 1 / q
    a = wls(basis(z1, z2), y, w); return np.sum((a - alpha_star)**2)


def run_hls(L, kind):
    z1, z2, q = draw('CS (Christoffel)', m); w = 1 / q
    B = basis(z1, z2); s = sig_fun(z1, z2)
    if kind == 'HLS-0': p = np.full(m, 1 / m)
    else:
        p = w * s * np.sqrt((B**2).sum(1)); p /= p.sum()
    Li = np.maximum(1, np.round(p * L)).astype(int)
    ybar = f_fun(z1, z2) + s * rng.standard_normal(m) / np.sqrt(Li)
    a = wls(B, ybar, w); return np.sum((a - alpha_star)**2), Li.sum()


gammas = [10, 30, 100, 300, 1000]; reps = args.reps
rows = []; t0 = time.time()
for g in gammas:
    L = g * m
    for k in dens:
        for r in range(reps): rows.append((g, L, k, run_single(k, L), L))
    for kind in ['HLS-0', 'HLS-1']:
        for r in range(reps):
            e, Lu = run_hls(L, kind); rows.append((g, L, kind, e, Lu))
df = pd.DataFrame(rows, columns=['gamma', 'L', 'method', 'excess', 'L_used'])
df['mse'] = OPT + df['excess']


def pred(method, L):
    if method in pred_ss: return pred_ss[method] / L
    bias = n * OPT / m
    if method == 'HLS-0': return bias + n * I_sig2 / L
    return bias + ((n / m) * I_sig2 + (1 - 1 / m) * I_sqrt**2) / L


summ = df.groupby(['method', 'gamma']).agg(L=('L', 'first'), L_used=('L_used', 'mean'),
        mean_excess=('excess', 'mean'), median_excess=('excess', 'median'), mean_mse=('mse', 'mean')).reset_index()
summ['pred_excess'] = [pred(mt, L) for mt, L in zip(summ.method, summ.L)]
summ['obs/pred'] = summ.mean_excess / summ.pred_excess
print(f"first study: {time.time()-t0:.0f}s")

# defensive mixtures q_θ = θ Φ/n + (1-θ) σ√Φ/∫σ√Φ: fixed θ and θ_L = min(1/2, 5 n log n / L)
base_cs, base_na = Phi / n, dens['NA-pure (σ√Φ)']


def add_mix(name, th):
    dens[name] = th * base_cs + (1 - th) * base_na
    cdfs[name] = np.cumsum(dens[name].ravel()) / dens[name].sum()
    return mean(Phi * (SIG**2 + R**2) / dens[name]), (Phi / dens[name]).max()


for th in [0.1, 0.02]:
    v, k = add_mix(f'NA-mix θ={th}', th)
    print(f"θ={th}: κ={k:.0f}  V(q) = {v:.4f}")
rows2 = []
for g in gammas:
    L = g * m
    thL = min(0.5, 5 * n * np.log(n) / L)
    vL, kL = add_mix('NA-mix θ_L', thL)
    for name in ['NA-mix θ=0.1', 'NA-mix θ=0.02', 'NA-mix θ_L']:
        for r in range(reps):
            rows2.append((g, L, name, run_single(name, L), L, thL if name == 'NA-mix θ_L' else np.nan,
                          (vL if name == 'NA-mix θ_L' else mean(Phi * (SIG**2 + R**2) / dens[name])) / L))
df2 = pd.DataFrame(rows2, columns=['gamma', 'L', 'method', 'excess', 'L_used', 'theta', 'pred_excess'])
df2['mse'] = OPT + df2['excess']
s2 = df2.groupby(['method', 'gamma']).agg(L=('L', 'first'), L_used=('L_used', 'mean'), mean_excess=('excess', 'mean'),
        median_excess=('excess', 'median'), mean_mse=('mse', 'mean'), pred_excess=('pred_excess', 'first')).reset_index()
s2['obs/pred'] = s2.mean_excess / s2.pred_excess
summ_all = pd.concat([summ, s2], ignore_index=True)
summ_all.to_csv(out_dir() / 'sec6_constants_summary.csv', index=False)
pd.concat([df, df2.drop(columns=['theta', 'pred_excess'])]).to_csv(out_dir('raw') / 'sec6_constants_raw.csv', index=False)
pd.set_option('display.width', 200)
print(summ_all.to_string(index=False, float_format=lambda v: f"{v:.3e}"))

# exact error of HLS-0/HLS-1 conditional on the m points, averaged over point sets
fR = lambda z1, z2: f_fun(z1, z2) - (V1(z1) @ A * V1(z2)).sum(1)   # e = f - f*


def hls_exact(L, kind, ndraw=400):
    out = []
    for _ in range(ndraw):
        z1, z2, q = draw('CS (Christoffel)', m); w = 1 / q
        B = basis(z1, z2); s = sig_fun(z1, z2)
        p = np.full(m, 1 / m) if kind == 'HLS-0' else w * s * np.sqrt((B**2).sum(1))
        p = p / p.sum(); Li = np.maximum(1, np.round(p * L))
        Aw = B * np.sqrt(w / m)[:, None]; P = np.linalg.pinv(Aw)
        var = np.sum((P**2) * (w * s**2 / (m * Li))[None, :])
        bias = np.sum((P @ (np.sqrt(w / m) * fR(z1, z2)))**2)
        out.append(var + bias)
    return np.mean(out)


obs = summ.set_index(['method', 'gamma'])['mean_excess']
chk = []
for kind in ['HLS-0', 'HLS-1']:
    for g in [10, 100, 1000]:
        ex = hls_exact(g * m, kind)
        chk.append((kind, g, ex, obs[(kind, g)], obs[(kind, g)] / ex))
        print(f"{kind} γ={g:5d}: exact E[error | X] = {ex:.3e}   simulated = {obs[(kind, g)]:.3e}   ratio = {obs[(kind, g)]/ex:.3f}")
pd.DataFrame(chk, columns=['method', 'gamma', 'exact_conditional_excess', 'simulated_excess', 'simulated/exact']).to_csv(
    out_dir() / 'sec6_hls_conditional_check.csv', index=False)
print(f"done in {time.time()-t0:.0f}s")
