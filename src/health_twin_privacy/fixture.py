# SPDX-License-Identifier: MIT
"""Independent, deterministic artificial fixture; not a DMSS.R export or patient data."""
import numpy as np
from .dmss import Client, absorption, window_arrays


def make_clients(hours=12,seed=123):
    if hours<1 or 24%hours: raise ValueError('hours must divide 24')
    rng=np.random.default_rng(seed); clients=[]; n=20*288; dt=1/12
    for j in range(10):
        doses=np.zeros((n,3))
        for day in range(20):
            for meal in (84,156,228):
                t=day*288+meal+int(rng.integers(-8,9)); doses[t,0]=rng.uniform(3,8); doses[t,1]=doses[t,0]*rng.uniform(.3,.55)
            doses[day*288+72,2]=rng.uniform(.6,1.3)
        rates=absorption(doses); g=np.empty(n+1); eq=140+3*j; tau=3+j*.2; a=np.exp(-dt/tau); g[0]=eq
        for t in range(n):
            g[t+1]=eq+(g[t]-eq)*a+tau*(1-a)*(rates[t]@np.array([12+j*.5,-20-j,-65]))
        g+=rng.normal(0,4,len(g)); steps=hours*12
        splits=[window_arrays(g,doses,rates,np.arange(lo,hi-steps+1,steps),steps) for lo,hi in [(2*288,14*288),(14*288,17*288),(17*288,20*288)]]
        clients.append(Client(f'fixture-{j+1:02}',*splits,20*1440))
    return clients
