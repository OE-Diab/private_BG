# SPDX-License-Identifier: MIT
"""Virtual aggregation server: receives model updates, never dataset objects."""
import numpy as np
import jax

from .client import ClientUpdate
from .cnn_privacy import private_aggregate


def aggregate(updates, counts):
    """Sample-weighted FedAvg on encoder parameters."""
    weights = np.asarray(counts, dtype=float)
    weights = weights / weights.sum()
    return jax.tree.map(
        lambda *xs: sum(float(w) * x for w, x in zip(weights, xs)), *updates
    )


class FederatedServer:
    def __init__(self, encoder, mode, clip, sigma, noise_source, noise_rng):
        if mode not in ('federated', 'private'):
            raise ValueError('Server requires federated or private mode')
        self.encoder = encoder
        self.mode = mode
        self.clip = clip
        self.sigma = sigma
        self.noise_source = noise_source
        self.noise_rng = noise_rng

    def broadcast(self):
        """Return the current immutable JAX arrays in the encoder tree."""
        return jax.tree.map(lambda x: x, self.encoder)

    def aggregate(self, updates: list[ClientUpdate]):
        """Replace global weights; the noisy strategy uses uniform weights."""
        fitted = [update.encoder for update in updates]
        if self.mode == 'federated':
            self.encoder = aggregate(fitted, [u.sample_count for u in updates])
        else:
            self.encoder = private_aggregate(
                self.encoder, fitted, self.clip, self.sigma,
                self.noise_source, self.noise_rng,
            )
        return self.encoder
