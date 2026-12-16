"""Lemma 4.8 (boundary layer): smallest eigenvalue of the Gram matrix of a boundary strip of width delta.

All computations in 80-digit arithmetic (mpmath), with Gauss quadrature that is exact for the
polynomial integrands.
  1-D:  lambda_min(h(delta)) / (C_J delta^(2J+1)) -> 1 as delta -> 0, J = floor(p/2),
        C_J = (J!)^4 (4J+1)! / (2^(2J) (2J+1) ((2J)!)^4).
  2-D tensor space Q_p: eigenvalues are exactly 1 - (1 - eta_k)(1 - eta_l), checked against a direct
        2-D quadrature; lambda_min / (d C_J delta^(2J+1)) -> 1 with d = 2.
  2-D total-degree space P_p: fitted exponent of lambda_min against 2 floor(p/4) + 1.

Output (results/): lemma_boundary_layer.csv. Run time: about 15 seconds.
"""
import sys
from pathlib import Path
import mpmath as mp, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hetsample import out_dir

mp.mp.dps = 80
def legs(x, p):
    P = [mp.mpf(1), x]
    for k in range(1, p): P.append(((2*k+1)*x*P[k]-k*P[k-1])/(k+1))
    return [P[k]*mp.sqrt(2*k+1) for k in range(p+1)]
GN = {}
def gauss(N):
    if N not in GN:
        xs, ws = [], []
        for i in range(1, N+1):           # Newton on Legendre roots
            x = mp.cos(mp.pi*(i-mp.mpf(1)/4)/(N+mp.mpf(1)/2))
            for _ in range(100):
                p0, p1 = mp.mpf(1), x
                for k in range(1, N): p0, p1 = p1, ((2*k+1)*x*p1-k*p0)/(k+1)
                dp = N*(x*p1-p0)/(x*x-1); dx = p1/dp; x -= dx
                if abs(dx) < mp.mpf(10)**(-75): break
            p0, p1 = mp.mpf(1), x
            for k in range(1, N): p0, p1 = p1, ((2*k+1)*x*p1-k*p0)/(k+1)
            dp = N*(x*p1-p0)/(x*x-1)
            xs.append(x); ws.append(2/((1-x*x)*dp*dp))
        GN[N] = (xs, ws)
    return GN[N]
def h1d(p, d):   # 1-D boundary-layer Gram: ∫_{|x|>1-d} L_i L_j dx/2, exact Gauss on the two end intervals
    xs, ws = gauss(p+2); H = mp.zeros(p+1)
    for a, b in [(1-d, mp.mpf(1)), (mp.mpf(-1), -1+d)]:
        for x, w in zip(xs, ws):
            t = (a+b)/2 + (b-a)/2*x; L = legs(t, p); ww = w*(b-a)/2/2
            for i in range(p+1):
                for j in range(p+1): H[i,j] += ww*L[i]*L[j]
    return H
def CJ(J): return mp.factorial(J)**4*mp.factorial(4*J+1)/(2**(2*J)*(2*J+1)*mp.factorial(2*J)**4)
rows = []
deltas = [mp.mpf(10)**(-e) for e in (1, 2, 3, 4)]
print("1-D: λ_min(h(δ)) / (C_J δ^(2J+1)),  J = floor(p/2)")
for p in range(0, 9):
    J = p//2; out = []
    for d in deltas:
        lam = min(mp.eigsy(h1d(p, d))[0]); out.append(lam/(CJ(J)*d**(2*J+1)))
        rows.append(('1D', p, J, float(d), float(lam), float(CJ(J)*d**(2*J+1))))
    print(f"  p={p} J={J} C_J={float(CJ(J)):.5f}: ratio at δ=1e-1..1e-4: " + ", ".join(f"{float(r):.5f}" for r in out))
# 2-D tensor: eigenvalues 1 - (1-η_k)(1-η_l) exactly; check against a direct 2-D quadrature for p=3, δ=1e-2
def h2d_direct(p, d, total=None):
    idx = [(i,j) for i in range(p+1) for j in range(p+1) if (total is None or i+j <= total)]
    xs, ws = gauss(p+2); G = mp.zeros(len(idx))
    one = mp.mpf(1)
    # Z = square minus inner square: integrate over 4 non-overlapping rectangles
    rects = [((1-d, one), (-one, one)), ((-one, -1+d), (-one, one)), ((-1+d, 1-d), (1-d, one)), ((-1+d, 1-d), (-one, -1+d))]
    for (a1,b1),(a2,b2) in rects:
        for x1, w1 in zip(xs, ws):
            t1 = (a1+b1)/2+(b1-a1)/2*x1; L1 = legs(t1, p)
            for x2, w2 in zip(xs, ws):
                t2 = (a2+b2)/2+(b2-a2)/2*x2; L2 = legs(t2, p)
                ww = w1*w2*(b1-a1)*(b2-a2)/16
                vals = [L1[i]*L2[j] for i,j in idx]
                for r in range(len(idx)):
                    for c in range(r, len(idx)): G[r,c] += ww*vals[r]*vals[c]
    for r in range(len(idx)):
        for c in range(r): G[r,c] = G[c,r]
    return G
p, d = 3, mp.mpf('0.01')
eta = mp.eigsy(h1d(p, d))[0]
tens = sorted([1-(1-eta[k])*(1-eta[l]) for k in range(p+1) for l in range(p+1)])
direct = sorted(mp.eigsy(h2d_direct(p, d))[0])
print(f"\n2-D tensor p=3, δ=0.01: max |tensor formula − direct| / λ = {float(max(abs(a-b)/b for a,b in zip(tens, direct))):.2e}")
print("2-D tensor: λ_min / (2 C_J δ^(2J+1))")
for p in range(1, 7):
    J = p//2; out = []
    for d in deltas:
        eta = mp.eigsy(h1d(p, d))[0]; lam = min(1-(1-eta[k])*(1-eta[l]) for k in range(p+1) for l in range(p+1))
        out.append(lam/(2*CJ(J)*d**(2*J+1))); rows.append(('2D tensor', p, J, float(d), float(lam), float(2*CJ(J)*d**(2*J+1))))
    print(f"  p={p} n={(p+1)**2} J={J}: " + ", ".join(f"{float(r):.5f}" for r in out))
print("2-D total degree: fitted exponent of λ_min between δ=1e-2 and 1e-3, vs 2·floor(p/4)+1")
for p in range(1, 9):
    lams = [min(mp.eigsy(h2d_direct(p, d, total=p))[0]) for d in (mp.mpf('0.01'), mp.mpf('0.001'))]
    slope = mp.log(lams[0]/lams[1])/mp.log(10)
    rows.append(('2D total', p, p//4, 0.01, float(lams[0]), float('nan'))); rows.append(('2D total', p, p//4, 0.001, float(lams[1]), float('nan')))
    print(f"  p={p} n={(p+1)*(p+2)//2}: slope {float(slope):.3f} (theory {2*(p//4)+1})")
pd.DataFrame(rows, columns=['space','p','J','delta','lambda_min','theory']).to_csv(out_dir() / 'lemma_boundary_layer.csv', index=False)
