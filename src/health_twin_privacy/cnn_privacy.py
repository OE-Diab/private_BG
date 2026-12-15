# SPDX-License-Identifier: MIT
"""Clipped uniform client aggregation and a conditional model-release accountant."""
import math
import numpy as np
import jax
import jax.numpy as jnp
from .privacy import gaussian_noise, epsilon_from_rounds


def private_aggregate(initial, updates, clip, sigma, source, rng):
    if not updates or not math.isfinite(clip) or not math.isfinite(sigma) or min(clip,sigma)<=0:
        raise ValueError('Positive finite clip and sigma and nonempty fixed roster required')
    leaves, structure = jax.tree.flatten(initial)
    base=np.concatenate([np.asarray(x,dtype=np.float64).ravel() for x in leaves])
    clipped=[]
    for fitted in updates:
        parts, st=jax.tree.flatten(fitted)
        if st!=structure: raise ValueError('Encoder structure mismatch')
        d=np.concatenate([np.asarray(x,dtype=np.float64).ravel() for x in parts])-base
        if not np.isfinite(d).all():
            # Keep roster and shape fixed even on numerical failure.
            d=np.zeros_like(base)
        norm=np.linalg.norm(d)
        clipped.append(d*min(1.,clip/max(norm,1e-30)))
    std=2*clip*sigma/len(updates)
    result=base+np.mean(clipped,axis=0)+gaussian_noise(base.size,std,source,rng)
    out=[]; pos=0
    for leaf in leaves:
        out.append(jnp.asarray(result[pos:pos+leaf.size].reshape(leaf.shape),dtype=leaf.dtype)); pos+=leaf.size
    return jax.tree.unflatten(structure,out)


def receipt(rounds, clip, sigma, delta, roster, source):
    if rounds<1 or not roster or len(set(roster))!=len(roster) or not all(math.isfinite(x) for x in (clip,sigma,delta)) or min(clip,sigma)<=0 or not 0<delta<1 or source not in ('system','seeded'):
        raise ValueError('Invalid accounting configuration')
    return {'schema':'cnn-model-release-v1','rounds':rounds,'clip':clip,'sigma':sigma,'delta':delta,
            'roster':list(roster),'noise_source':source,'adjacency':'replace one fixed client complete dataset',
            'release':'noisy global encoder checkpoints only','weighting':'uniform',
            'sensitivity':2*clip/len(roster),'noise_std':2*clip*sigma/len(roster),
            'epsilon_by_round':[{'round':r,'epsilon':epsilon_from_rounds(r,sigma,delta)} for r in range(1,rounds+1)],
            'clients':[{'id':j,'epsilon':epsilon_from_rounds(rounds,sigma,delta),'delta':delta} for j in roster],
            'status':'conditional ideal-Gaussian accounting; not attestation' if source=='system' else 'deterministic illustration; no DP claim'}


def verify(r):
    try:
        expected=receipt(r['rounds'],r['clip'],r['sigma'],r['delta'],r['roster'],r['noise_source'])
        return [] if r==expected else ['Receipt differs from independently recomputed fields']
    except (KeyError,ValueError,TypeError,OverflowError) as e: return [str(e)]
