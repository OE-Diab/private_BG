# SPDX-License-Identifier: MIT
import unittest
import numpy as np
try:
    import jax
    import jax.numpy as jnp
    from health_twin_privacy.dmss import absorption,window_arrays
    from health_twin_privacy.model import init_encoder,init_patient,simulate,loss_fn,kl_diag
    from health_twin_privacy.physiology import fphys,REFERENCE
    from health_twin_privacy.variational_fl import aggregate,step,adam_init
    AVAILABLE=True
except ImportError:
    AVAILABLE=False

@unittest.skipUnless(AVAILABLE,'Install .[dmss]')
class VariationalTests(unittest.TestCase):
    def test_absorption_causal_and_mass(self):
        d=np.zeros((2000,3)); d[2]=[1,2,3]; r=absorption(d)
        np.testing.assert_array_equal(r[:2],0)
        np.testing.assert_allclose(r.sum(0)/12,d.sum(0),rtol=1e-4)
    def test_window_endpoints(self):
        y=np.arange(13,dtype=float); d=np.zeros((12,3)); w=window_arrays(y,d,d,np.array([0,6]),6)
        np.testing.assert_array_equal(w['y'][0],np.arange(1,7)); np.testing.assert_array_equal(w['y'][1],np.arange(7,13))
        np.testing.assert_array_equal(w['y0'],[0,6])
    def test_physiology_grad_and_equilibrium(self):
        r=jnp.zeros((12,3)); g=fphys(r,REFERENCE[0],REFERENCE)
        np.testing.assert_allclose(g,REFERENCE[0]); self.assertTrue(np.isfinite(jax.grad(lambda p:fphys(r,120.,p).sum())(REFERENCE)).all())
    def test_kl(self):
        mu=jnp.zeros(5); sd=jnp.ones(5); self.assertAlmostEqual(float(kl_diag(mu,sd,mu,sd)),0)
        self.assertAlmostEqual(float(kl_diag(mu+1,sd,mu,sd)),2.5)
    def test_positive_sampling_and_update(self):
        key=jax.random.PRNGKey(0); p=init_encoder(key); local=init_patient()
        batch={'u':jnp.ones((2,12,4))*.2,'rates':jnp.zeros((2,12,3)),'y0':jnp.ones(2)*120,'y':jnp.ones((2,12))*125}
        sim,mu,sd,params=simulate(p,batch,key,3)
        self.assertEqual(sim.shape,(3,2,12)); self.assertTrue(np.all(np.asarray(params)>0)); self.assertTrue(np.all(np.asarray(sd)>0))
        a,b,_,_,l=step(p,local,adam_init(p),adam_init(local),batch,key,.003,3)
        self.assertTrue(np.isfinite(l)); self.assertFalse(np.allclose(p['w3'],a['w3'])); self.assertFalse(np.allclose(local['mean'],b['mean']))
    def test_fedavg(self):
        a=aggregate([{'w':jnp.array([1.,2.])},{'w':jnp.array([3.,4.])}],[1,3]); np.testing.assert_allclose(a['w'],[2.5,3.5])
