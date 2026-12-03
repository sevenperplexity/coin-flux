# coin-flux

Author: Shing Hang Lam (independent researcher). Code accompanying the draft manuscript *Flux dependence of minimum-error discrimination of three pure states, and a product rule for several markers* (not peer reviewed).

It checks, numerically, the statements of the manuscript:

| Statement | Test |
|---|---|
| Moment identities `Tr G^3`, `det G` for 3x3 Gram matrices; flux enters only through `cos(Phi)` | `test_moment_identities` |
| Divided-difference derivative `d/de3 sum f(lambda_k) = f'[l1,l2,l3] > 0` for `f = sqrt`, agreeing with finite differences | `test_divided_difference_...` |
| Renyi entropies: order < 2 decrease with flux, order 2 flux-blind, order > 2 increase | `test_renyi_directions` |
| Equal moduli, equal priors: SRM formula equals the numerical optimum and decreases with flux | `test_srm_formula_...` |
| Arbitrary moduli and priors: numerical monotonicity (**not proved**) | `test_general_moduli_...` |
| Hadamard product rule for product states; interior flux from two qubit markers | `test_hadamard_rule_...` |

## Use

```
pip install -r requirements.txt
pip install -e .
pytest -q
python scripts/reproduce_numbers.py      # writes results/summary.json and prints the tables
```

## Status

All numerical work is by the author, with large-language-model assistance in drafting and coding; it has not been independently reviewed. Random seeds are fixed in the tests. The iterative discrimination algorithm is the one of Jezek, Rehacek and Fiurasek (Phys. Rev. A 68, 012305 (2003)), started from the square-root measurement, and each result is accompanied by the dual certificate `min_i lambda_min(Y - p_i rho_i)`, which should be non-negative up to rounding.

License: MIT.
