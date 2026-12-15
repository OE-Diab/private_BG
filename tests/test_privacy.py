# SPDX-License-Identifier: MIT
import unittest
from unittest.mock import patch
import numpy as np
import jax.numpy as jnp
from health_twin_privacy.cnn_privacy import private_aggregate,receipt,verify
from health_twin_privacy.fixture import make_clients

class PrivacyTests(unittest.TestCase):
    def test_whole_tree_clipping_and_sensitivity(self):
        base={'a':jnp.array([0.]),'b':jnp.array([0.])}
        ups=[{'a':jnp.array([3.]),'b':jnp.array([4.])},base]
        with patch('health_twin_privacy.cnn_privacy.gaussian_noise',return_value=np.zeros(2)) as noise:
            out=private_aggregate(base,ups,1.,2.,'system',None)
        np.testing.assert_allclose([float(out['a'][0]),float(out['b'][0])],[.3,.4],rtol=1e-6)
        self.assertEqual(noise.call_args.args[1],2.)
    def test_receipt_and_tamper(self):
        r=receipt(4,.15,2.,1e-5,['a','b'],'system')
        self.assertEqual(verify(r),[]); self.assertAlmostEqual(r['clients'][0]['epsilon'],.5+2*np.sqrt(.5*np.log(1e5)))
        self.assertEqual(r['clients'][0]['epsilon'],r['clients'][1]['epsilon'])
        r['clients'][0]['epsilon']=0; self.assertTrue(verify(r))
    def test_seeded_label(self):
        self.assertIn('no DP claim',receipt(1,1,1,1e-5,['a'],'seeded')['status'])
    def test_fixture(self):
        clients=make_clients(); self.assertEqual(len(clients),10)
        self.assertEqual([len(clients[0].train['y']),len(clients[0].val['y']),len(clients[0].test['y'])],[24,6,6])
    def test_invalid_configuration(self):
        with self.assertRaises(ValueError): receipt(4,.15,float('nan'),1e-5,['a'],'system')
        with self.assertRaises(ValueError): receipt(4,.15,2.,1e-5,['a','a'],'system')
