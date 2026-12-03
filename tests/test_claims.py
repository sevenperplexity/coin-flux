"""Numerical checks behind each claim of the manuscript. Run: pytest -q"""
import math
import numpy as np
import pytest
from coin_flux import (circulant_gram, gram_from_states, flux, allowed_phi_max, hadamard_product,
                       states_from_gram, random_gram3, renyi_entropy, det_gram3, dspec_de3,
                       popt_iterative, popt_circulant_srm, guessing_advantage)
from coin_flux.gram import gram3


def wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


def test_moment_identities():
    rng = np.random.default_rng(1)
    for _ in range(300):
        g, pm, mk = random_gram3(rng)
        phi = rng.uniform(0, pm)
        G = mk(phi)
        if np.linalg.eigvalsh(G).min() < -1e-12:
            continue
        t3 = np.trace(G @ G @ G).real
        pred = 3 + 3 * np.sum(np.abs(G - np.eye(3)) ** 2) + 6 * np.prod(g) * math.cos(phi)
        assert abs(t3 - pred) < 1e-12
        assert abs(np.linalg.det(G).real - det_gram3(*g, phi)) < 1e-12
        assert abs(np.trace(G @ G).real - (3 + np.sum(np.abs(G - np.eye(3)) ** 2))) < 1e-12


def test_divided_difference_derivative_positive_and_matches_finite_difference():
    rng = np.random.default_rng(2)
    n = 0
    for _ in range(300):
        g, pm, mk = random_gram3(rng)
        if pm < 0.2:
            continue
        phi = rng.uniform(0.05, pm - 0.02)
        lam = np.linalg.eigvalsh(mk(phi))
        if lam.min() < 1e-6:
            continue
        d = dspec_de3(lam, lambda x: 0.5 / np.sqrt(x))
        assert d > 0
        h = 1e-6
        lam2 = np.linalg.eigvalsh(mk(phi + h))
        fd = (np.sqrt(np.clip(lam2, 0, None)).sum() - np.sqrt(lam).sum()) / h / (-2 * np.prod(g) * math.sin(phi))
        assert abs(d - fd) < 1e-3 * max(1, abs(d))
        n += 1
    assert n > 100


def test_renyi_directions():
    rng = np.random.default_rng(3)
    for _ in range(80):
        g, pm, mk = random_gram3(rng)
        if pm < 0.2:
            continue
        phis = np.linspace(0, pm, 20)
        for alpha, sign in ((0.5, -1), (1.0, -1), (1.5, -1), (3.0, +1)):
            S = [renyi_entropy(np.clip(np.linalg.eigvalsh(mk(p)), 0, None) / 3, alpha) for p in phis]
            assert np.all(sign * np.diff(S) >= -1e-9)
        S2 = [renyi_entropy(np.clip(np.linalg.eigvalsh(mk(p)), 0, None) / 3, 2.0) for p in phis]
        assert np.ptp(S2) < 1e-9


def test_srm_formula_matches_iterative_optimum_and_decreases_with_flux():
    kap = 0.6
    phmax = math.acos((3 * kap**2 - 1) / (2 * kap**3))
    prev = 1.0
    for phi in np.linspace(0, phmax, 8):
        G = circulant_gram(kap, phi)
        P_srm = popt_circulant_srm(G)
        P_it, cert = popt_iterative(states_from_gram(G))
        assert abs(P_srm - P_it) < 1e-8 and cert > -1e-5
        assert P_srm <= prev + 1e-12
        prev = P_srm


def test_general_moduli_and_priors_numerical_monotonicity():
    rng = np.random.default_rng(4)
    ok = 0
    for _ in range(40):
        g, pm, mk = random_gram3(rng)
        if pm < 0.2:
            continue
        pri = rng.dirichlet(np.ones(3) * 2)
        Ps = []
        for phi in np.linspace(0, pm, 8):
            P, cert = popt_iterative(states_from_gram(mk(phi)), priors=pri, iters=1500)
            if cert < -1e-5:
                Ps = None
                break
            Ps.append(P)
        if Ps is not None:
            assert np.all(np.diff(Ps) <= 1e-6)
            ok += 1
    assert ok > 20


def test_hadamard_rule_for_product_states():
    G1 = circulant_gram(0.5, math.pi)
    k2 = 0.8
    G2 = circulant_gram(k2, math.acos((3 * k2**2 - 1) / (2 * k2**3)))
    s1, s2 = states_from_gram(G1), states_from_gram(G2)
    prod = [np.kron(a, b) for a, b in zip(s1, s2)]
    Gp = gram_from_states(prod)
    Gt = hadamard_product(G1, G2)
    assert np.abs(Gp - Gt).max() < 1e-12
    assert abs(abs(Gt[0, 1]) - 0.5 * 0.8) < 1e-12
    assert abs(wrap(flux(Gt) - wrap(flux(G1) + flux(G2)))) < 1e-9
    P_srm = popt_circulant_srm(Gt)
    P_it, cert = popt_iterative(prod)
    assert abs(P_srm - P_it) < 1e-8 and cert > -1e-5
    assert abs(guessing_advantage(P_srm) - 0.82375) < 1e-4
    assert np.linalg.det(Gt).real > 0.3
