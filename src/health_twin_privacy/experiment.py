# SPDX-License-Identifier: MIT
"""Experiment orchestration: rounds, RNG streams and reference training modes."""
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import jax

from .client import FederatedClient
from .model import init_encoder
from .optimization import adam_init, batch_at, mean_loss, step
from .server import FederatedServer


@dataclass(frozen=True)
class TrainingConfig:
    rounds: int = 10
    epochs: int = 1
    batch_size: int = 8
    lr: float = .003
    samples: int = 4
    seed: int = 42
    clip: float = .015
    sigma: float = 2.
    noise_source: str = 'system'


class TrainingResult(NamedTuple):
    encoder: Any
    patient_priors: dict
    local_encoders: dict
    history: list


def _centralized_round(clients, encoder, optimizer, rng, key, cfg):
    """Reference mode: one optimizer and mixed patient minibatches."""
    jobs = []
    for _ in range(cfg.epochs):
        epoch = []
        for client in clients:
            idx = rng.permutation(len(client.dataset.train['y']))
            epoch.extend((client, idx[s:s + cfg.batch_size])
                         for s in range(0, len(idx), cfg.batch_size))
        rng.shuffle(epoch)
        jobs.extend(epoch)
    losses = []
    for client, idx in jobs:
        key, sub = jax.random.split(key)
        encoder, client.prior, optimizer, client.prior_optimizer, loss = step(
            encoder, client.prior, optimizer, client.prior_optimizer,
            batch_at(client.dataset.train, idx), sub, cfg.lr, cfg.samples,
        )
        losses.append((float(loss), len(idx)))
    return encoder, optimizer, key, losses


def _client_round(clients, server, mode, rng, key, round_index, cfg):
    """Dispatch local training, collect model updates, then aggregate."""
    updates, losses = [], []
    shared_encoder = server.broadcast() if server is not None else None
    for index, client in enumerate(clients):
        initial = shared_encoder if server is not None else client.encoder
        if mode == 'private':
            # Preserve independent public client/round training RNG streams.
            # Aggregation noise uses a separate RNG, OS-backed by default.
            local_rng = np.random.default_rng(
                np.random.SeedSequence([cfg.seed, round_index, index, 771])
            )
            local_key = jax.random.fold_in(
                jax.random.fold_in(jax.random.PRNGKey(cfg.seed), round_index), index
            )
            update, _, loss = client.fit(
                initial, local_rng, local_key, cfg.epochs, cfg.batch_size, cfg.lr, cfg.samples
            )
        else:
            update, key, loss = client.fit(
                initial, rng, key, cfg.epochs, cfg.batch_size, cfg.lr, cfg.samples
            )
        if server is not None:
            updates.append(update)
        losses.append((loss, update.sample_count))
    if server is not None:
        server.aggregate(updates)
    return key, losses


def run_training(datasets, mode, cfg):
    """Single-process orchestration, not a network transport or trust boundary."""
    if mode not in ('federated', 'private', 'centralized', 'local'):
        raise ValueError('Unknown mode')
    key = jax.random.PRNGKey(cfg.seed)
    encoder = init_encoder(key)
    initial_encoder = encoder
    rng = np.random.default_rng(cfg.seed)
    clients = [FederatedClient(dataset, encoder) for dataset in datasets]
    optimizer = adam_init(encoder)
    server = (
        FederatedServer(encoder, mode, cfg.clip, cfg.sigma, cfg.noise_source,
                        np.random.default_rng(cfg.seed + 3000))
        if mode in ('federated', 'private') else None
    )
    history = []
    for round_index in range(cfg.rounds):
        if mode == 'centralized':
            encoder, optimizer, key, losses = _centralized_round(
                clients, encoder, optimizer, rng, key, cfg
            )
        else:
            key, losses = _client_round(clients, server, mode, rng, key, round_index, cfg)
            if server is not None:
                encoder = server.encoder
        average = mean_loss(losses)
        if not np.isfinite(average):
            raise FloatingPointError('Non-finite training loss')
        history.append(average)
        print(f'{mode} round {round_index + 1}/{cfg.rounds}: train objective {average:.3f}',
              flush=True)
    # Synthetic-only evaluation has access to local state; the server does not.
    return TrainingResult(
        encoder, {c.id: c.prior for c in clients},
        {c.id: c.encoder if mode == 'local' else initial_encoder for c in clients}, history,
    )
