"""Numerical checks: time-step convergence and system size, at f = 0.2, door 1.2 m."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
from pedsim.runner import sweep

def summ(recs, label):
    Tp = [r['exit_time'][r['is_pusher']].mean() for r in recs]
    Tn = [r['exit_time'][~r['is_pusher']].mean() for r in recs]
    J = [len(r['exit_time']) / r['exit_time'].max() for r in recs]
    s = (f'{label:28s} Tp={np.mean(Tp):6.1f}+-{np.std(Tp, ddof=1)/np.sqrt(len(Tp)):4.1f}  '
         f'Tn={np.mean(Tn):6.1f}+-{np.std(Tn, ddof=1)/np.sqrt(len(Tn)):4.1f}  J={np.mean(J):5.2f}')
    print(s); return s

if __name__ == '__main__':
    out = []
    base = {'f': 0.2, 'door': 1.2}
    out.append(summ(sweep({'dt': [1e-3]}, range(10), base), 'dt = 1.0 ms (default)'))
    out.append(summ(sweep({'dt': [5e-4]}, range(10), base), 'dt = 0.5 ms'))
    out.append(summ(sweep({'N': [300], 'L': [16.0], 'W': [14.0]}, range(6), base), 'N = 300, room 16 x 14 m'))
    open('results/checks.txt', 'w').write('\n'.join(out) + '\n')
