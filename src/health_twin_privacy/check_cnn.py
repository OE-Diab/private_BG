# SPDX-License-Identifier: MIT
"""Check receipt arithmetic, not server behavior."""
import argparse,json,math
from pathlib import Path
from .cnn_privacy import verify

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('receipt',type=Path); p.add_argument('--client'); p.add_argument('--max-epsilon',type=float); a=p.parse_args()
    r=json.loads(a.receipt.read_text()); errors=verify(r)
    if errors: p.exit(1,'; '.join(errors)+'\n')
    if r['noise_source']=='seeded': p.exit(1,'Seeded illustration: no DP protection claim.\n')
    clients=[c for c in r['clients'] if a.client is None or c['id']==a.client]
    if not clients: p.exit(1,'Unknown client\n')
    if a.max_epsilon is not None and (not math.isfinite(a.max_epsilon) or a.max_epsilon<=0 or any(c['epsilon']>a.max_epsilon for c in clients)): p.exit(1,'Declared budget rejected\n')
    for c in clients: print(f"{c['id']}: conditional epsilon={c['epsilon']:.4f}, delta={c['delta']}")
    print('Arithmetic consistent; clipping, randomness, training and hidden releases NOT verified.')
if __name__=='__main__': main()
