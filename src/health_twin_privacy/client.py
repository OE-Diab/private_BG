# SPDX-License-Identifier: MIT
"""A virtual patient client with persistent, local-only training state."""
from dataclasses import dataclass
from typing import Any

from .dmss import Client as PatientDataset
from .model import init_patient
from .optimization import adam_init, local_train


@dataclass(frozen=True)
class ClientUpdate:
    """Only the model update and its weight; no patient records or prior."""
    encoder: Any
    sample_count: int


class FederatedClient:
    def __init__(self, dataset: PatientDataset, initial_encoder):
        self.dataset = dataset
        self.encoder = initial_encoder
        self.prior = init_patient()
        self.prior_optimizer = adam_init(self.prior)

    @property
    def id(self):
        return self.dataset.id

    def fit(self, encoder, rng, key, epochs, batch_size, lr, samples):
        """Fit on this patient's training split and retain personalized state.

        Return the update and separate synthetic-only diagnostic loss and RNG.
        The latter two are for the experiment runner, not the server API.
        """
        self.encoder, self.prior, self.prior_optimizer, key, loss = local_train(
            encoder, self.prior, self.prior_optimizer, self.dataset.train,
            rng, key, epochs, batch_size, lr, samples,
        )
        return ClientUpdate(self.encoder, len(self.dataset.train['y'])), key, loss
