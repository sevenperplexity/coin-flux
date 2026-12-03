"""Gram-matrix flux, spectral monotonicity and minimum-error discrimination of three pure states."""
from .gram import (circulant_gram, gram_from_states, flux, allowed_phi_max, hadamard_product,
                   states_from_gram, random_gram3)
from .spectral import renyi_entropy, det_gram3, dspec_de3, spectral_sum
from .discrimination import popt_iterative, popt_circulant_srm, guessing_advantage
__version__ = "0.1.0"
