"""Main experiment: pusher fraction f x door width w (alpha=0.3, beta=2)."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from pedsim.runner import sweep, save

F = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.0]
DOORS = [1.0, 1.2, 1.4, 1.8]

if __name__ == '__main__':
    nseeds = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    t = time.time()
    recs = sweep({'door': DOORS, 'f': F}, seeds=range(nseeds))
    save(recs, 'results/main_sweep.npy')
    print(f'{len(recs)} runs in {time.time()-t:.0f} s')
