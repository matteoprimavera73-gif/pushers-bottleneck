"""Steady state (re-injection) extras at door 1.2 m:
(a) pusher aggressiveness: speed ratio beta and repulsion ratio alpha;
(b) system size: N = 300 in a 16 m x 14 m room."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from pedsim.runner import sweep_steady

F = [0.0, 0.1, 0.2, 0.3, 0.5]

if __name__ == '__main__':
    t = time.time()
    kw = dict(t_run=300.0, t_warm=60.0)
    recs = sweep_steady({'beta': [1.33, 2.67], 'f': F}, range(4), {'door': 1.2, 'alpha': 0.3}, **kw)
    recs += sweep_steady({'alpha': [0.1, 1.0], 'f': F}, range(4), {'door': 1.2, 'beta': 2.0}, **kw)
    np.save('results/steady_aggressiveness.npy', np.array(recs, dtype=object), allow_pickle=True)
    print(f'aggressiveness: {len(recs)} runs in {time.time()-t:.0f} s', flush=True)
    t = time.time()
    recs = sweep_steady({'f': [0.0, 0.3, 0.4, 0.5]}, range(3), {'door': 1.2, 'N': 300, 'L': 16.0, 'W': 14.0}, **kw)
    np.save('results/steady_N300.npy', np.array(recs, dtype=object), allow_pickle=True)
    print(f'N=300: {len(recs)} runs in {time.time()-t:.0f} s')
