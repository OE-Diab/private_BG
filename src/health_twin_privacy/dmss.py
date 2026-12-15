# SPDX-License-Identifier: MIT
"""Read the supplied DMSS.R export without extracting or publishing it."""
from dataclasses import dataclass
import re, zipfile
import numpy as np
import pandas as pd

TIME='time (min)'
GLUCOSE='subjE.Gs conc'
SENSOR='Sensors.<replace me>-'
MEAL='inputs.mealCHO'
BOLUS='inputs.subqInsulin_Normal-Bolus Use'
BASAL='inputs.slowRelInsulin_Standard Long Acting'
DT=5/60
# Fixed reference absorption time constants (hours), not fitted DMSS parameters.
TAUS=(0.55,0.8,9.0)

@dataclass
class Client:
    id: str
    train: dict
    val: dict
    test: dict
    minutes: int


def absorption(doses, dt=DT):
    """Two serial first-order pools, causal and mass-conserving discrete update.
    doses[t] enters at start of interval t; output is amount exiting per hour.
    Fixed zero initial pools; discard first 48 h as burn-in.
    """
    doses=np.asarray(doses,dtype=np.float64)
    a=np.exp(-dt/np.array(TAUS)); x=np.zeros(3); z=np.zeros(3)
    rates=np.empty_like(doses)
    for t,d in enumerate(doses):
        x+=d; q=(1-a)*x; x-=q; z+=q; out=(1-a)*z; z-=out; rates[t]=out/dt
    return rates.astype(np.float32)


def window_arrays(y,doses,rates,starts,steps):
    # Encode observed glucose at left endpoints, plus dose amounts in the interval.
    # Decoder predicts endpoints 1..T conditional on observed endpoint 0.
    idx=starts[:,None]+np.arange(steps)[None,:]
    enc=np.concatenate(((y[idx][...,None]-140)/50,doses[idx]),axis=-1)
    return {'u':enc.astype(np.float32),'rates':rates[idx].astype(np.float32),
            'y0':y[starts].astype(np.float32),'y':y[idx+1].astype(np.float32),
            'start_min':starts*5}


def load_clients(path, hours=12, glucose='interstitial'):
    if hours<1 or 24%hours: raise ValueError('hours must divide 24')
    if glucose not in ('interstitial','sensor'): raise ValueError('invalid glucose source')
    gc=GLUCOSE if glucose=='interstitial' else SENSOR
    clients=[]; steps=hours*12
    with zipfile.ZipFile(path) as z:
        names=sorted(n for n in z.namelist() if re.search(r'adult#\d+\.csv$',n))
        if not names: raise ValueError('No adult patient CSVs found')
        for name in names:
            with z.open(name) as f: df=pd.read_csv(f,usecols=[TIME,gc,MEAL,BOLUS,BASAL])
            a=df[[TIME,gc,MEAL,BOLUS,BASAL]].to_numpy(dtype=float)
            if not np.isfinite(a).all() or a[0,0]!=0 or not np.all(np.diff(a[:,0])==1) or np.any(a[:,2:]<0):
                raise ValueError(f'Invalid time grid or signals: {name}')
            n=(len(a)-1)//5; days=n//288
            if days<10: raise ValueError('Need at least ten complete days')
            n=days*288
            y=a[:n*5+1:5,1].astype(np.float32)
            # Integrate rates over five 1-minute intervals; fixed scaling preserves dose.
            doses=a[:n*5,2:].reshape(n,5,3).sum(1)/np.array([10000.,10000.,100000.])
            rates=absorption(doses)
            b1=int(days*.7)*288; b2=int(days*.85)*288
            # No shared target timestamps; split-boundary glucose can initialize next split.
            splits=[]
            for lo,hi in [(2*288,b1),(b1,b2),(b2,n)]:
                starts=np.arange(lo,hi-steps+1,steps,dtype=int)
                splits.append(window_arrays(y,doses,rates,starts,steps))
            cid=re.search(r'adult#(\d+)',name).group(1)
            clients.append(Client(cid,*splits,days*1440))
    if len({c.id for c in clients})!=len(clients): raise ValueError('Duplicate patient IDs')
    return clients
