# SPDX-License-Identifier: MIT
"""Local numerical training primitives; no federation or reporting."""
from functools import partial

import jax
import jax.numpy as jnp

from .model import loss_fn


def adam_init(tree):
    zeros = jax.tree.map(jnp.zeros_like, tree)
    return zeros, zeros, jnp.array(0)


def adam(params, grad, state, lr):
    m, v, t = state
    t = t + 1
    m = jax.tree.map(lambda a, g: .9 * a + .1 * g, m, grad)
    v = jax.tree.map(lambda a, g: .999 * a + .001 * g * g, v, grad)
    new = jax.tree.map(
        lambda p, a, b: p - lr * (a / (1 - .9**t)) / (jnp.sqrt(b / (1 - .999**t)) + 1e-8),
        params, m, v,
    )
    return new, (m, v, t)


@partial(jax.jit, static_argnames=('k',))
def step(phi, local, os_phi, os_local, batch, key, lr, k):
    """One minibatch: optimize the encoder and the patient's own prior."""
    loss, (gp, gl) = jax.value_and_grad(loss_fn, argnums=(0, 1))(
        phi, local, batch, key, k
    )
    phi, os_phi = adam(phi, gp, os_phi, lr)
    local, os_local = adam(local, gl, os_local, lr)
    return phi, local, os_phi, os_local, loss


def batch_at(data, idx):
    return {k: jnp.asarray(data[k][idx]) for k in ('u', 'rates', 'y0', 'y', 'signs', 'reference') if k in data}


def local_train(phi, local, os_local, data, rng, key, epochs, batch_size, lr, k):
    """Start a fresh encoder optimizer; retain the patient's optimizer state."""
    os_phi = adam_init(phi)
    losses = []
    for _ in range(epochs):
        indices = rng.permutation(len(data['y']))
        for start in range(0, len(indices), batch_size):
            idx = indices[start:start + batch_size]
            key, sub = jax.random.split(key)
            phi, local, os_phi, os_local, loss = step(
                phi, local, os_phi, os_local, batch_at(data, idx), sub, lr, k
            )
            losses.append((float(loss), len(idx)))
    return phi, local, os_local, key, mean_loss(losses)


def mean_loss(losses):
    return sum(loss * count for loss, count in losses) / sum(count for _, count in losses)
