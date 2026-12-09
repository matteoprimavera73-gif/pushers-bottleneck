"""Validation: reproduce 'faster is slower' (Helbing et al. 2000) with f = 0."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from pedsim.runner import sweep, save

if __name__ == '__main__':
    t = time.time()
    recs = sweep({'v0_n': [0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]},
                 seeds=range(8), base={'f': 0.0, 'door': 1.0})
    save(recs, 'results/faster_is_slower.npy')
    print(f'{len(recs)} runs in {time.time()-t:.0f} s')
