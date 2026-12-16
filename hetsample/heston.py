"""Heston nested-simulation problem of Section 7.2.

Three independent Heston assets. An outer scenario is the state (S_i, v_i), i = 1..3, at the
risk horizon tau; the value f(x) is the discounted expected payoff at maturity given x, computed
exactly by Fourier inversion; one evaluation is one inner path, simulated with exact CIR
(noncentral chi-square) variance steps and an exact conditional draw of the log-price.
"""
import numpy as np
from scipy import stats

r, tau, Tp = 0.02, 0.25, 0.75            # interest rate, risk horizon, remaining maturity (T = 1)
S0 = 100.0
# per asset: mean-reversion speed, long-run variance, volatility of variance, correlation
PAR = [(2.0, 0.04, 0.5, -0.7), (1.5, 0.06, 0.6, -0.5), (3.0, 0.03, 0.4, -0.8)]
KP, K1, K2 = 90.0, 100.0, 120.0          # strikes: put 90, call 100, call 120
disc = np.exp(-r * Tp)
NSTEP = 16                                # variance steps of an inner path (the integral of v is the only approximation)

# Books (portfolios): A = per asset long put 90 + call spread 100/120 (hedged); B = long calls 100 with weights 1, 3, 6
PORT = {'A': dict(w=(1, 1, 1), pay=lambda ST: np.maximum(KP - ST, 0) + np.maximum(ST - K1, 0) - np.maximum(ST - K2, 0)),
        'B': dict(w=(1, 3, 6), pay=lambda ST: np.maximum(ST - K1, 0))}


def cf(u, lnS, v, p):
    """E[exp(i u ln S_T) | S, v] (Albrecher et al. form); u complex array (nu,), lnS, v arrays (N,)."""
    ka, th, xi, rho = p
    u = u[None, :]
    b = ka - rho * xi * 1j * u
    d = np.sqrt(b**2 + xi**2 * (1j * u + u**2))
    g = (b - d) / (b + d)
    e = np.exp(-d * Tp)
    C = ka * th / xi**2 * ((b - d) * Tp - 2 * np.log((1 - g * e) / (1 - g)))
    D = (b - d) / xi**2 * (1 - e) / (1 - g * e)
    return np.exp(1j * u * (lnS[:, None] + r * Tp) + C + D * v[:, None])


# Gauss-Legendre nodes on u in (0, 150], split into panels for accuracy
_xg, _wg = np.polynomial.legendre.leggauss(64)
_edges = np.array([0, 2, 6, 15, 35, 70, 150.0])
UN = np.concatenate([(a + b) / 2 + (b - a) / 2 * _xg for a, b in zip(_edges[:-1], _edges[1:])])
UW = np.concatenate([(b - a) / 2 * _wg for a, b in zip(_edges[:-1], _edges[1:])])


def _truncated_moments(lnS, vv, p):
    """T[(j, K)] = E[S_T^j 1{S_T >= K}] for j = 0, 1, 2 and K in (KP, K1, K2); T[(j, 0)] = E[S_T^j]."""
    T = {}
    for j in (0, 1, 2):
        Ej = cf(np.array([-1j * j]), lnS, vv, p)[:, 0].real
        phij = cf(UN - 1j * j, lnS, vv, p) / Ej[:, None]
        for K in (KP, K1, K2):
            T[(j, K)] = Ej * (0.5 + (np.exp(-1j * UN * np.log(K))[None, :] * phij / (1j * UN[None, :])).real @ UW / np.pi)
        T[(j, 0)] = Ej
    return T


def payoff_pieces(Sx, v, p, chunk=4096):
    """Discounted first and second moments of the payoff pieces of one asset:
    p1, p2 (put 90), cs1, cs2 (call spread 100/120), c1, c2 (call 100)."""
    out = {k: np.empty(len(Sx)) for k in ('p1', 'p2', 'cs1', 'cs2', 'c1', 'c2')}
    for s in range(0, len(Sx), chunk):
        T = _truncated_moments(np.log(Sx[s:s + chunk]), v[s:s + chunk], p)
        lt = lambda j, K: T[(j, 0)] - T[(j, K)]
        sl = slice(s, s + chunk)
        out['p1'][sl] = disc * (90 * lt(0, KP) - lt(1, KP))
        out['p2'][sl] = disc**2 * (8100 * lt(0, KP) - 180 * lt(1, KP) + lt(2, KP))
        out['cs1'][sl] = disc * ((T[(1, K1)] - T[(1, K2)]) - 100 * (T[(0, K1)] - T[(0, K2)]) + 20 * T[(0, K2)])
        out['cs2'][sl] = disc**2 * ((T[(2, K1)] - T[(2, K2)]) - 200 * (T[(1, K1)] - T[(1, K2)])
                                     + 1e4 * (T[(0, K1)] - T[(0, K2)]) + 400 * T[(0, K2)])
        out['c1'][sl] = disc * (T[(1, K1)] - 100 * T[(0, K1)])
        out['c2'][sl] = disc**2 * (T[(2, K1)] - 200 * T[(1, K1)] + 1e4 * T[(0, K1)])
    return out


def book_moments(S, V):
    """Exact value f and inner-noise variance of books A and B at the scenarios (S, V)."""
    PC = [payoff_pieces(S[i], V[i], PAR[i]) for i in range(3)]
    FA = sum(PC[i]['p1'] + PC[i]['cs1'] for i in range(3))
    VA = sum((PC[i]['p2'] + PC[i]['cs2']) - (PC[i]['p1'] + PC[i]['cs1'])**2 for i in range(3))
    FB = sum(w * PC[i]['c1'] for i, w in enumerate((1, 3, 6)))
    VB = sum(w**2 * (PC[i]['c2'] - PC[i]['c1']**2) for i, w in enumerate((1, 3, 6)))
    return FA, VA, FB, VB


def scen(X):
    """Map quantiles x in [0,1]^6 to the scenario (S_i, v_i): S lognormal with stressed volatility
    1.5 sqrt(theta), v from its exact CIR marginal at the horizon started at v0 = theta."""
    S, V = [], []
    for i, (ka, th, xi, rho) in enumerate(PAR):
        z = stats.norm.ppf(X[:, 2 * i])
        S.append(S0 * np.exp((r - 0.5 * 2.25 * th) * tau + 1.5 * np.sqrt(th * tau) * z))
        c = xi**2 * (1 - np.exp(-ka * tau)) / (4 * ka)
        V.append(c * stats.ncx2.ppf(X[:, 2 * i + 1], 4 * ka * th / xi**2, th * np.exp(-ka * tau) / c))
    return S, V


def simulate_book(S, V, idx, port, rng):
    """One inner path per index in idx (scenarios S[i][idx], V[i][idx]); returns the discounted book payoff."""
    y = 0.0
    for i, p in enumerate(PAR):
        ka, th, xi, rho = p
        dt = Tp / NSTEP
        c = xi**2 * (1 - np.exp(-ka * dt)) / (4 * ka)
        df = 4 * ka * th / xi**2
        v0 = V[i][idx]
        vt = v0.copy()
        I = 0.5 * vt * dt
        for _ in range(NSTEP):
            vt = c * rng.noncentral_chisquare(df, vt * np.exp(-ka * dt) / c)
            I += vt * dt
        I -= 0.5 * vt * dt                # trapezoidal rule for the integral of v
        lnST = (np.log(S[i][idx]) + r * Tp - 0.5 * I + rho / xi * (vt - v0 - ka * th * Tp + ka * I)
                + np.sqrt((1 - rho**2) * I) * rng.standard_normal(len(idx)))
        y = y + port['w'][i] * disc * port['pay'](np.exp(lnST))
    return y


# ---------------------------------------------------------------------------
# Scenario grid, exact reference values and polynomial spaces
# ---------------------------------------------------------------------------
Q_GRID = 2**16


def load_grid(verbose=True):
    """Scrambled Sobol grid of 2^16 scenario quantiles in [0,1]^6 with the exact value and noise variance
    of both books. Computed once (about 30 s) and cached in results/cache/heston_grid.npz."""
    import time
    from scipy.stats import qmc
    from . import CACHE
    path = CACHE / 'heston_grid.npz'
    if not path.exists():
        t0 = time.time()
        Xu = qmc.Sobol(6, scramble=True, seed=20261215).random(Q_GRID)
        S, V = scen(Xu)
        FA, VA, FB, VB = book_moments(S, V)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(path, Xu=Xu, S=np.array(S), V=np.array(V), FA=FA, VA=VA, FB=FB, VB=VB)
        if verbose: print(f"exact reference values on {Q_GRID} scenarios: {time.time()-t0:.0f}s (cached in {path.name})")
    return dict(np.load(path))


def _orthonormalize(Bm):
    """Columns orthonormal for the empirical measure of the grid; also returns the R factor."""
    Qm, R = np.linalg.qr(Bm)
    return np.sqrt(Bm.shape[0]) * Qm, R


def hermite_basis(Xu, deg, return_R=False):
    """Hermite polynomials of total degree <= deg in the normal coordinates z = Phi^-1(u),
    orthonormalized on the grid (n = C(deg+6, 6) columns)."""
    import itertools
    from math import factorial
    Z = stats.norm.ppf(Xu); Q = len(Xu)
    H = {0: np.ones_like(Z), 1: Z.copy()}
    for k in range(1, deg): H[k + 1] = Z * H[k] - k * H[k - 1]
    for k in H: H[k] = H[k] / np.sqrt(factorial(k))
    A_ = [a for a in itertools.product(range(deg + 1), repeat=6) if sum(a) <= deg]
    Bm = np.empty((Q, len(A_)))
    for c, a in enumerate(A_):
        col = np.ones(Q)
        for j in range(6):
            if a[j]: col = col * H[a[j]][:, j]
        Bm[:, c] = col
    U, R = _orthonormalize(Bm)
    return (U, R) if return_R else U


def legendre_basis(Xu, deg):
    """Legendre polynomials of total degree <= deg in the quantile coordinates u, orthonormalized on the grid."""
    import itertools
    Q = len(Xu)
    leg = lambda x, k: np.polynomial.legendre.legval(2 * x - 1, np.eye(k + 1)[k]) * np.sqrt(2 * k + 1)
    L1 = {k: np.column_stack([leg(Xu[:, j], k) for j in range(6)]) for k in range(deg + 1)}
    A_ = [a for a in itertools.product(range(deg + 1), repeat=6) if sum(a) <= deg]
    Bm = np.empty((Q, len(A_)))
    for c, a in enumerate(A_):
        col = np.ones(Q)
        for j in range(6):
            if a[j]: col *= L1[a[j]][:, j]
        Bm[:, c] = col
    return _orthonormalize(Bm)[0]
