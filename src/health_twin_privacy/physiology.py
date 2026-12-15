# SPDX-License-Identifier: MIT
"""Differentiable reduced-order glucose dynamics, NOT the DMSS.R simulator."""
import jax
import jax.numpy as jnp
from .dmss import DT

PARAM_NAMES=('equilibrium_glucose_mg_dl','glucose_relaxation_hours','meal_gain_mg_dl_per_10g',
             'bolus_gain_mg_dl_per_10000pmol','basal_gain_mg_dl_per_100000pmol')
REFERENCE=jnp.array([150.,4.,14.,25.,100.],dtype=jnp.float32)


def fphys(rates,y0,p,signs=None):
    """Rates [T,3], p [5]; return glucose at interval right endpoints.
    dG/dt=(G_eq-G)/tau + sum(gain * signed drive).
    Defaults to legacy (+,-,-); Patient_N uses (+,+,-).
    Exact zero-order-hold update for G, with piecewise-constant profile-specific inputs.
    """
    base,tau,gm,gb,gl=p
    if signs is None: signs=jnp.array([1.,-1.,-1.])
    a=jnp.exp(-DT/tau); b=-tau*jnp.expm1(-DT/tau)
    def step(g,r):
        new=base+(g-base)*a+b*(gm*r[0]*signs[0]+gb*r[1]*signs[1]+gl*r[2]*signs[2]); return new,new
    return jax.lax.scan(step,y0,rates)[1]
