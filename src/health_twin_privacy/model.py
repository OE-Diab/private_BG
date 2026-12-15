# SPDX-License-Identifier: MIT
"""Variational CNN encoder with diagonal log-parameter distributions."""
import jax
import jax.numpy as jnp
from .physiology import REFERENCE, fphys
D=5
LOGREF=jnp.log(REFERENCE)


def init_encoder(key):
    k1,k2,k3=jax.random.split(key,3)
    return {'w1':jax.random.normal(k1,(7,4,16))*jnp.sqrt(2/28),'b1':jnp.zeros(16),
            'w2':jax.random.normal(k2,(5,16,24))*jnp.sqrt(2/80),'b2':jnp.zeros(24),
            'w3':jax.random.normal(k3,(48,2*D))*.01,'b3':jnp.zeros(2*D)}


def init_patient():
    return {'mean':jnp.zeros(D),'scale':jnp.zeros(D)}


def scale(raw): return .025+.475*jax.nn.sigmoid(raw-1.)


def encode(phi,u,logref=LOGREF):
    def conv(x,w,b):
        return jax.nn.gelu(jax.lax.conv_general_dilated(x,w,(1,),'SAME',dimension_numbers=('NWC','WIO','NWC'))+b)
    h=conv(u,phi['w1'],phi['b1']); h=conv(h,phi['w2'],phi['b2'])
    h=jnp.concatenate((h.mean(1),h.max(1)),axis=-1)
    out=h@phi['w3']+phi['b3']
    return logref+1.5*jnp.tanh(out[:,:D]),scale(out[:,D:])


def patient_distribution(local,logref=LOGREF):
    return logref+1.5*jnp.tanh(local['mean']),scale(local['scale'])


def kl_diag(mu,sd,prior_mu,prior_sd):
    return jnp.sum(jnp.log(prior_sd/sd)+(sd**2+(mu-prior_mu)**2)/(2*prior_sd**2)-.5,axis=-1)


def simulate(phi,batch,key,k):
    logref=jnp.log(batch['reference']) if 'reference' in batch else LOGREF
    mu,sd=encode(phi,batch['u'],logref)
    eps=jax.random.normal(key,(k,)+mu.shape)
    p=jnp.exp(mu[None]+sd[None]*eps)
    if 'signs' in batch:
        sim=jax.vmap(jax.vmap(fphys,in_axes=(0,0,0,0)),in_axes=(None,None,0,None))(batch['rates'],batch['y0'],p,batch['signs'])
    else:
        sim=jax.vmap(jax.vmap(fphys,in_axes=(0,0,0)),in_axes=(None,None,0))(batch['rates'],batch['y0'],p)
    return sim,mu,sd,p


def loss_fn(phi,local,batch,key,k=4):
    sim,mu,sd,_=simulate(phi,batch,key,k)
    pm,ps=patient_distribution(local,jnp.log(batch['reference']) if 'reference' in batch else LOGREF)
    # Sum log likelihood over trajectory endpoints, average MC samples and segments.
    nll=jnp.mean(jnp.sum(.5*((batch['y'][None]-sim)/20.)**2+jnp.log(20*jnp.sqrt(2*jnp.pi)),axis=-1),axis=0)
    kl=kl_diag(mu,sd,pm,ps)
    return jnp.mean(nll+kl)
