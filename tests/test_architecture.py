# SPDX-License-Identifier: MIT
import unittest
from dataclasses import fields
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from health_twin_privacy.client import ClientUpdate, FederatedClient
from health_twin_privacy.dmss import Client
from health_twin_privacy.server import FederatedServer


class ArchitectureTests(unittest.TestCase):
    def test_update_contract_and_persistent_prior(self):
        dataset = Client('test', {'y': np.zeros((2, 1))}, {}, {}, 1)
        base = {'w': jnp.array([0.])}
        client = FederatedClient(dataset, base)
        fitted = {'w': jnp.array([1.])}
        prior = {'mean': jnp.ones(5), 'scale': jnp.zeros(5)}
        prior_opt = object()
        key = jax.random.PRNGKey(0)
        rng = np.random.default_rng(42)
        with patch('health_twin_privacy.client.local_train', return_value=(fitted, prior, prior_opt, key, 3.)) as fit:
            update, _, _ = client.fit(base, rng, key, 1, 8, .003, 4)
            self.assertEqual({f.name for f in fields(update)}, {'encoder', 'sample_count'})
            self.assertEqual(update.sample_count, 2)
            self.assertIs(fit.call_args.args[3], dataset.train)
            self.assertIs(client.prior, prior)
            self.assertIs(client.prior_optimizer, prior_opt)
            client.fit(base, rng, key, 1, 8, .003, 4)
            self.assertIs(fit.call_args.args[1], prior)
            self.assertIs(fit.call_args.args[2], prior_opt)

    def test_server_aggregates_updates_only(self):
        server = FederatedServer({'w': jnp.array([0.])}, 'federated', .015, 2., 'seeded', None)
        snapshot = server.broadcast()
        server.aggregate([ClientUpdate({'w': jnp.array([1.])}, 1),
                          ClientUpdate({'w': jnp.array([3.])}, 3)])
        np.testing.assert_array_equal(snapshot['w'], [0.])
        np.testing.assert_array_equal(server.broadcast()['w'], [2.5])

    def test_private_aggregation_ignores_sample_count(self):
        base = {'w': jnp.array([0.])}
        server = FederatedServer(base, 'private', 1., 2., 'seeded', None)
        with patch('health_twin_privacy.cnn_privacy.gaussian_noise', return_value=np.zeros(1)):
            server.aggregate([ClientUpdate({'w': jnp.array([2.])}, 1), ClientUpdate(base, 100)])
        np.testing.assert_allclose(server.encoder['w'], [.5])
