"""Recompute the numbers quoted in the manuscript. Run: python scripts/reproduce_numbers.py"""
import json, math, os
import numpy as np
from coin_flux import (circulant_gram, hadamard_product, states_from_gram, renyi_entropy,
                       popt_iterative, popt_circulant_srm, guessing_advantage)


def phimax(kappa):
    x = (3 * kappa**2 - 1) / (2 * kappa**3)
    return math.pi if x <= -1 else math.acos(x)


out = {"table_kappa_0.6": [], "table_two_markers": []}
kap = 0.6
for phi in (0.0, 0.35, 0.70, 1.05, phimax(kap)):
    G = circulant_gram(kap, phi)
    mu = np.clip(np.linalg.eigvalsh(G), 0, None) / 3
    out["table_kappa_0.6"].append({
        "phi": phi, "S_0.5": renyi_entropy(mu, 0.5), "S_1": renyi_entropy(mu, 1.0),
        "S_2": renyi_entropy(mu, 2.0), "S_3": renyi_entropy(mu, 3.0),
        "D3": guessing_advantage(popt_circulant_srm(G))})
cases = [((0.50, math.pi), (0.80, phimax(0.8))), ((0.60, phimax(0.6)), (0.80, phimax(0.8))),
         ((0.70, phimax(0.7)), (0.90, 0.0)), ((0.60, phimax(0.6)), (0.60, phimax(0.6)))]
for (k1, p1), (k2, p2) in cases:
    G1, G2 = circulant_gram(k1, p1), circulant_gram(k2, p2)
    Gt = hadamard_product(G1, G2)
    prod = [np.kron(a, b) for a, b in zip(states_from_gram(G1), states_from_gram(G2))]
    P_it, cert = popt_iterative(prod)
    mu = np.clip(np.linalg.eigvalsh(Gt), 0, None) / 3
    phi_tot = abs(np.angle(Gt[0, 1] * Gt[1, 2] * Gt[2, 0]))
    out["table_two_markers"].append({
        "marker1": [k1, p1], "marker2": [k2, p2], "kappa": abs(Gt[0, 1]), "Phi": phi_tot,
        "det": float(np.linalg.det(Gt).real), "dim": len(prod[0]),
        "D3_formula": guessing_advantage(popt_circulant_srm(Gt)),
        "D3_optimiser": guessing_advantage(P_it), "certificate": cert, "S": renyi_entropy(mu, 1.0)})
os.makedirs("results", exist_ok=True)
with open("results/summary.json", "w") as f:
    json.dump(out, f, indent=1)
for k, v in out.items():
    print(k)
    for row in v:
        print("  ", {a: (round(b, 5) if isinstance(b, float) else b) for a, b in row.items()})
