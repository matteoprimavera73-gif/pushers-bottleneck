"""Main experiment, open boundary with re-injection (steady state, f fixed in time):
pusher fraction f x door width w, alpha = 0.3, beta = 2."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from pedsim.runner import sweep_steady

F = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]
DOORS = [1.0, 1.2, 1.4, 1.8]

if __name__ == '__main__':
    nseeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    t = time.time()
    recs = sweep_steady({'door': DOORS, 'f': F}, seeds=range(nseeds), t_run=300.0, t_warm=60.0)
    np.save('results/steady_sweep.npy', np.array(recs, dtype=object), allow_pickle=True)
    print(f'{len(recs)} runs in {time.time()-t:.0f} s')
