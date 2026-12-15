# SPDX-License-Identifier: MIT
"""Conditional, user-level Gaussian-mechanism accounting for fixed participation.

For *replacement* of one complete client's dataset, clipping each client update
at C and averaging a fixed m clients has L2 sensitivity at most 2*C/m.
Independent Gaussian noise of std sigma*(2*C/m) per model coordinate gives
rho=1/(2*sigma**2) zCDP per round (ideal Gaussian assumption), summed over
rounds. Convert to (epsilon, delta)-DP: eps = rho + 2 sqrt(rho ln(1/delta)).

IMPORTANT: Only the aggregated public model is within this accounting. It does
not protect each individual client update from the aggregator, nor logs, local
patient state, evaluation releases or outputs outside this mechanism.
"""
import math
import secrets
import numpy as np


def clip_l2(delta: np.ndarray, bound: float) -> np.ndarray:
    if bound <= 0:
        raise ValueError("Clipping bound must be positive")
    norm = float(np.linalg.norm(delta))
    return delta * min(1.0, bound / max(norm, 1e-12))


def epsilon_from_rounds(rounds: int, sigma: float, delta: float) -> float:
    if rounds < 0 or sigma <= 0 or not 0 < delta < 1:
        raise ValueError("Invalid privacy accounting arguments")
    rho = rounds / (2 * sigma * sigma)
    return float(rho + 2 * math.sqrt(rho * math.log(1 / delta)))


def gaussian_noise(size: int, std: float, source: str, seeded_rng: np.random.Generator | None) -> np.ndarray:
    if source == "system":
        # Unseeded OS-backed randomness. Exact ideal-Gaussian mathematical guarantees
        # depend on assumptions about practical floating-point sampling.
        rng = secrets.SystemRandom()
        return np.asarray([rng.normalvariate(0.0, std) for _ in range(size)])
    if source == "seeded":
        if seeded_rng is None:
            raise ValueError("A seeded RNG is required for deterministic demonstration")
        return seeded_rng.normal(0.0, std, size=size)
    raise ValueError("noise_source must be 'system' or 'seeded'")
