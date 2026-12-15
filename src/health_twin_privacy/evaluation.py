# SPDX-License-Identifier: MIT
"""Retrospective reconstruction metrics; synthetic-only experiment outputs."""
from functools import partial
import numpy as np
import jax
import jax.numpy as jnp

from .model import simulate, patient_distribution
from .optimization import batch_at


@partial(jax.jit, static_argnames=('k',))
def predict(phi, batch, key, k):
    return simulate(phi, batch, key, k)


def evaluate(clients, trained, mode, split='test', seed=800, k=32):
    phi, local, per_phi, _ = trained
    key = jax.random.PRNGKey(seed)
    rows, examples, errors = [], [], []
    for client in clients:
        data = getattr(client, split)
        key, sub = jax.random.split(key)
        encoder = per_phi[client.id] if mode == 'local' else phi
        sim, _, _, _ = predict(encoder, batch_at(data, np.arange(len(data['y']))), sub, k)
        sim = np.asarray(sim)
        prediction = sim.mean(0)
        error = prediction - data['y']
        errors.append(error.ravel())
        pm, ps = (patient_distribution(local[client.id], jnp.log(data['reference'][0]))
                  if 'reference' in data else patient_distribution(local[client.id]))
        rows.append({
            'client': client.id, 'segments': len(error),
            'rmse': float(np.sqrt(np.mean(error**2))), 'mae': float(np.mean(np.abs(error))),
            'patient_log_mean': np.asarray(pm).tolist(), 'patient_log_sd': np.asarray(ps).tolist(),
        })
        examples.append({
            'client': client.id, 'start_min': int(data['start_min'][0]),
            'observed': data['y'][0], 'mean': prediction[0],
            'lo': np.quantile(sim[:, 0], .05, axis=0),
            'hi': np.quantile(sim[:, 0], .95, axis=0),
        })
    e = np.concatenate(errors)
    return {'rmse': float(np.sqrt(np.mean(e**2))), 'mae': float(np.mean(np.abs(e))),
            'patients': rows}, examples
