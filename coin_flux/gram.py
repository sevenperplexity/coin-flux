"""Gram matrices of N pure states: moduli, flux (Bargmann invariant) and the Hadamard product rule."""
import numpy as np


def gram_from_states(states):
    """Gram matrix G_jk = <s_j|s_k> for a list of state vectors."""
    return np.array([[np.vdot(a, b) for b in states] for a in states])


def flux(G):
    """Gauge-invariant flux Phi = arg(G12 G23 G31) of a 3x3 Gram matrix, in (-pi, pi]."""
    return float(np.angle(G[0, 1] * G[1, 2] * G[2, 0]))


def circulant_gram(kappa, phi, n=3):
    """Circulant Gram matrix with G[j, j+1] = kappa * exp(i phi / n) (equal moduli, total flux phi for n=3)."""
    G = np.eye(n, dtype=complex)
    for j in range(n):
        G[j, (j + 1) % n] = kappa * np.exp(1j * phi / n)
        G[(j + 1) % n, j] = kappa * np.exp(-1j * phi / n)
    return G


def allowed_phi_max(g12, g23, g31):
    """Largest |flux| for which the 3x3 Gram matrix with these moduli is positive semidefinite."""
    x = (g12**2 + g23**2 + g31**2 - 1) / (2 * g12 * g23 * g31)
    if x <= -1:
        return np.pi
    if x >= 1:
        return 0.0
    return float(np.arccos(x))


def gram3(g12, g23, g31, phi):
    """3x3 Gram matrix with the given moduli and flux (all flux placed on G31)."""
    G = np.eye(3, dtype=complex)
    G[0, 1] = G[1, 0] = g12
    G[1, 2] = G[2, 1] = g23
    G[2, 0] = g31 * np.exp(1j * phi)
    G[0, 2] = np.conj(G[2, 0])
    return G


def random_gram3(rng, lo=0.2, hi=0.95):
    """Random valid 3x3 Gram matrix; returns (moduli, Phi_max, function phi -> G)."""
    g = rng.uniform(lo, hi, 3)
    return g, allowed_phi_max(*g), (lambda phi: gram3(*g, phi))


def hadamard_product(*grams):
    """Gram matrix of product states: entry-wise product of the single-marker Gram matrices."""
    out = np.ones_like(grams[0])
    for G in grams:
        out = out * G
    return out


def states_from_gram(G, tol=1e-9):
    """Vectors (columns of the returned list) whose Gram matrix is G, in the minimal dimension."""
    w, v = np.linalg.eigh(G)
    keep = w > tol
    X = (v[:, keep] * np.sqrt(w[keep])).conj().T
    return [X[:, j] for j in range(G.shape[0])]
