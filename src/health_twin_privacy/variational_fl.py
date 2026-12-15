# SPDX-License-Identifier: MIT
"""Compatibility facade for the v0.3 training and evaluation API."""
from .experiment import TrainingConfig, run_training
from .optimization import adam_init, adam, step, batch_at, local_train
from .server import aggregate
from .evaluation import evaluate, predict


def train(clients, mode='federated', rounds=10, epochs=1, batch_size=8, lr=.003,
          k=4, seed=42, clip=.015, sigma=2., noise_source='system'):
    cfg = TrainingConfig(rounds, epochs, batch_size, lr, k, seed, clip, sigma, noise_source)
    return run_training(clients, mode, cfg)
