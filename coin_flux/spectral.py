"""Spectral invariants of a 3x3 Gram matrix and the divided-difference derivative of the monotonicity theorem."""
import numpy as np


def det_gram3(g12, g23, g31, phi):
    """det G = 1 - sum g^2 + 2 g12 g23 g31 cos(phi)."""
    return 1 - (g12**2 + g23**2 + g31**2) + 2 * g12 * g23 * g31 * np.cos(phi)


def spectral_sum(G, f):
    """sum_k f(lambda_k) over the eigenvalues of G."""
    return float(np.sum(f(np.clip(np.linalg.eigvalsh(G), 0, None))))


def dspec_de3(lams, fprime):
    """d/de3 sum_k f(lambda_k) at fixed e1, e2: second divided difference of f' at the eigenvalues."""
    s = 0.0
    for k in range(3):
        s += fprime(lams[k]) / np.prod([lams[k] - lams[j] for j in range(3) if j != k])
    return float(s)


def renyi_entropy(mu, alpha):
    """Renyi entropy (bits) of a probability vector; alpha=1 is the von Neumann entropy."""
    mu = np.asarray(mu, float)
    mu = mu[mu > 1e-14]
    if abs(alpha - 1) < 1e-9:
        return float(-np.sum(mu * np.log2(mu)))
    return float(np.log2(np.sum(mu**alpha)) / (1 - alpha))
