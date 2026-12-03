"""Minimum-error discrimination of pure states: iterative algorithm with dual certificate, and the SRM formula."""
import numpy as np


def _inv_sqrt(A, floor=1e-14):
    w, v = np.linalg.eigh((A + A.conj().T) / 2)
    w = np.clip(w, floor, None)
    return (v / np.sqrt(w)) @ v.conj().T


def popt_iterative(states, priors=None, iters=3000, tol=1e-13):
    """Optimal success probability by the Jezek-Rehacek-Fiurasek iteration started from the SRM.
    Returns (P_opt, certificate) where certificate = min_i lambda_min(Y - p_i rho_i) should be >= -small."""
    n = len(states)
    d = len(states[0])
    p = np.ones(n) / n if priors is None else np.asarray(priors, float)
    rho = [p[i] * np.outer(states[i], states[i].conj()) for i in range(n)]
    Pi = [np.outer(s, s.conj()) for s in states]
    Si = _inv_sqrt(sum(Pi))
    Pi = [Si @ P @ Si for P in Pi]
    last = 0.0
    for _ in range(iters):
        Lam = sum(r @ P @ r for r, P in zip(rho, Pi))
        Li = _inv_sqrt(Lam)
        Pi = [Li @ (r @ P @ r) @ Li for r, P in zip(rho, Pi)]
        val = sum(np.trace(r @ P).real for r, P in zip(rho, Pi))
        if abs(val - last) < tol:
            break
        last = val
    Y = sum(r @ P for r, P in zip(rho, Pi))
    Y = (Y + Y.conj().T) / 2
    cert = min(np.linalg.eigvalsh(Y - r).min() for r in rho)
    return float(val), float(cert)


def popt_circulant_srm(G):
    """P_opt = (sum_k sqrt(lambda_k))^2 / N^2 for a geometrically uniform (circulant Gram) ensemble, equal priors."""
    lam = np.clip(np.linalg.eigvalsh(G), 0, None)
    n = G.shape[0]
    return float(np.sum(np.sqrt(lam)) ** 2 / n**2)


def guessing_advantage(P, n=3):
    """D_N = (N P - 1)/(N - 1); equals sin(theta) for two states."""
    return (n * P - 1) / (n - 1)
