"""Section 7.2: exact reference values for the Heston problem, and the choice of polynomial degree.

1. Computes (or loads) the exact value f and inner-noise variance sigma^2 of books A and B on the
   2^16-point scenario grid by Fourier inversion, and checks them against 400,000 inner paths at six
   scenarios per book.
2. For Hermite polynomials in the normal coordinates (degrees 4-7) and Legendre polynomials in the
   quantile coordinates (degrees 4-6), prints and saves OPT and the predicted oracle error V*/L, from
   which the degree for each book and budget is chosen (minimal predicted total error OPT + V*/L).

Outputs (results/): app_heston_degree_selection.csv; results/cache/heston_grid.npz. Run time: about 3 minutes.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hetsample import out_dir
from hetsample.heston import PORT, scen, book_moments, simulate_book, load_grid, hermite_basis, legendre_basis

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument('--skip-validation', action='store_true', help='skip the Monte Carlo check')
args = ap.parse_args()

D = load_grid()
Xu = D['Xu']; Q = len(Xu)

if not args.skip_validation:
    rng = np.random.default_rng(1)
    Xt = np.array([[.5] * 6, [.05, .95, .5, .5, .9, .1], [.95, .05, .2, .8, .5, .5], [.3, .3, .7, .7, .99, .99],
                   [.01, .5, .99, .5, .5, .01], [.6, .1, .4, .9, .2, .6]])
    S, V = scen(Xt)
    FA, VA, FB, VB = book_moments(S, V)
    t0 = time.time()
    for book, F, VAR in [('A', FA, VA), ('B', FB, VB)]:
        print(f"book {book}: exact Fourier values against 400,000 inner paths")
        for k in range(6):
            Sk = [np.repeat(s[k], 400_000) for s in S]; Vk = [np.repeat(v[k], 400_000) for v in V]
            y = simulate_book(Sk, Vk, np.arange(400_000), PORT[book], rng)
            se = y.std() / np.sqrt(len(y)); sig = np.sqrt(max(VAR[k], 0))
            print(f"  scenario {k}: f = {F[k]:.4f}, MC {y.mean():.4f} (z = {(y.mean()-F[k])/se:+.2f});"
                  f"  σ = {sig:.4f}, MC sd {y.std():.4f}")
    print(f"  {time.time()-t0:.0f}s")

rows = []
for basis_name, bfun, degs in [('Hermite in z', hermite_basis, (4, 5, 6, 7)), ('Legendre in u', legendre_basis, (4, 5, 6))]:
    for deg in degs:
        t0 = time.time()
        U = bfun(Xu, deg); n = U.shape[1]; Phi = (U**2).sum(1)
        for book in ('A', 'B'):
            F, VAR = D['F' + book], D['V' + book]; SIG = np.sqrt(np.maximum(VAR, 0))
            al = U.T @ F / Q; OPT = np.mean(F**2) - al @ al; E2 = (F - U @ al)**2
            Vor = np.mean(np.sqrt(Phi * (SIG**2 + E2)))**2           # V* of the oracle design
            Vcs = n * np.mean(SIG**2 + E2); Vun = np.mean(Phi * (SIG**2 + E2))
            rows.append((basis_name, deg, n, book, OPT, Vor, Vor / 5e4, Vor / 5e5, OPT + Vor / 5e4, OPT + Vor / 5e5,
                         Vcs / Vor, Vun / Vor, Phi.max() / n))
        print(f"{basis_name}, degree {deg} (n = {n}): {time.time()-t0:.0f}s", flush=True)
        del U
df = pd.DataFrame(rows, columns=['basis', 'degree', 'n', 'book', 'OPT', 'V_star', 'V_star/L (L=5e4)', 'V_star/L (L=5e5)',
                                 'predicted total (L=5e4)', 'predicted total (L=5e5)', 'Christoffel/oracle variance',
                                 'uniform/oracle variance', 'max Phi/n'])
df.to_csv(out_dir() / 'app_heston_degree_selection.csv', index=False)
pd.set_option('display.width', 250)
print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
