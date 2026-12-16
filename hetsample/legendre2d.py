"""Tensor Legendre spaces, weighted least squares and grid samplers on [-1, 1]^2.

Used by the numerical-verification experiments of Section 6 of the paper.
The measure mu is the uniform probability measure on [-1, 1]^2.
"""
import numpy as np
from numpy.polynomial import legendre as Lg

# ---------------------------------------------------------------------------
# Test functions and noise levels of Section 6
# ---------------------------------------------------------------------------
def f_smooth(z1, z2):
    """Smooth test function f_s(x) = x1^2 x2 exp(x1 + x2)."""
    return z1**2 * z2 * np.exp(z1 + z2)


def f_kink(z1, z2):
    """Kinked test function f_k(x) = |x1 + x2 - 0.2| exp(x2)."""
    return np.abs(z1 + z2 - 0.2) * np.exp(z2)


def sigma1(z1, z2):
    """Noise level of the hybrid paper, sigma_1(x) = 2 (1.001 - ||x||_inf)^2 (nearly 0 at the boundary)."""
    return 2 * (1.001 - np.maximum(np.abs(z1), np.abs(z2)))**2


def sigma2(z1, z2):
    """Smooth noise level sigma_2(x) = 0.2 exp(1.2 x1) (1 + x2^2) >= 0.06."""
    return 0.2 * np.exp(1.2 * z1) * (1 + z2**2)


# ---------------------------------------------------------------------------
# Polynomial spaces
# ---------------------------------------------------------------------------
def V1(x, D):
    """Legendre polynomials of degree 0..D, orthonormal for the uniform probability measure on [-1, 1]."""
    return Lg.legvander(x, D) * np.sqrt(2 * np.arange(D + 1) + 1)


def basis(z1, z2, D):
    """Tensor Legendre basis of degree D in each variable; rows = points, columns = n = (D+1)^2."""
    a, b = V1(z1, D), V1(z2, D)
    return (a[:, :, None] * b[:, None, :]).reshape(len(z1), -1)


def wls(B, y, w):
    """Weighted least-squares coefficients: argmin_a sum_j w_j (y_j - B_j a)^2."""
    sw = np.sqrt(w)
    return np.linalg.lstsq(B * sw[:, None], y * sw, rcond=None)[0]


def composite_gauss(npan=40, k=20):
    """Composite Gauss-Legendre rule on [-1, 1] (npan panels, k nodes each), weights summing to 1."""
    x, w = Lg.leggauss(k)
    edges = np.linspace(-1, 1, npan + 1)
    X = np.concatenate([(a + b) / 2 + (b - a) / 2 * x for a, b in zip(edges[:-1], edges[1:])])
    W = np.concatenate([(b - a) / 2 * w for a, b in zip(edges[:-1], edges[1:])]) / 2
    return X, W


# ---------------------------------------------------------------------------
# Sampling from piecewise-constant densities on a G x G grid
# ---------------------------------------------------------------------------
def grid_centres(G=1000):
    """Cell centres of a uniform grid of G cells on [-1, 1]."""
    return -1 + (np.arange(G) + 0.5) * 2 / G


def grid_sampler(dens, c, rng):
    """Sampler for the density (w.r.t. mu) that is constant on the cells of the grid with centres c.

    Returns draw(N) -> (z1, z2, q): N i.i.d. points and the density value q at each point.
    """
    G = len(c)
    cdf = np.cumsum(dens.ravel())
    cdf /= cdf[-1]

    def draw(N):
        idx = np.minimum(np.searchsorted(cdf, rng.random(N)), G * G - 1)
        i, j = np.divmod(idx, G)
        return (c[i] + (rng.random(N) - 0.5) * 2 / G,
                c[j] + (rng.random(N) - 0.5) * 2 / G,
                dens.ravel()[idx])
    return draw
