"""Second control parameter: how aggressive pushers are (beta and alpha), door 1.2 m."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from pedsim.runner import sweep, save

F = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]

if __name__ == '__main__':
    nseeds = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    t = time.time()
    recs = sweep({'beta': [1.33, 2.0, 2.67], 'f': F}, seeds=range(nseeds),
                 base={'door': 1.2, 'alpha': 0.3})
    recs += sweep({'alpha': [0.1, 1.0], 'f': F}, seeds=range(nseeds),
                  base={'door': 1.2, 'beta': 2.0})
    save(recs, 'results/aggressiveness.npy')
    print(f'{len(recs)} runs in {time.time()-t:.0f} s')
