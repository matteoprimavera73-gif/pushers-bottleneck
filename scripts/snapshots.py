"""Snapshots of one evacuation (pushers in red) for the report and the talk."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle
from pedsim import SimParams, run_evacuation
from pedsim.model import make_walls

p = SimParams(f=0.2, door=1.2)
o = run_evacuation(p, seed=3, record=True)
H = o['pos_hist']
times = [0, 10, 30, 60]
fig, axes = plt.subplots(1, len(times), figsize=(4 * len(times), 3.8))
for ax, t in zip(axes, times):
    k = min(int(t / o['sample_dt']), len(H) - 1)
    for w in make_walls(p.L, p.W, p.door):
        ax.plot([w[0], w[2]], [w[1], w[3]], color='k', lw=2)
    ok = np.isfinite(H[k, :, 0])
    circ = [Circle(H[k, i], o['radius'][i]) for i in np.where(ok)[0]]
    col = ['#c0392b' if o['is_pusher'][i] else '#9a9a9a' for i in np.where(ok)[0]]
    ax.add_collection(PatchCollection(circ, facecolor=col, edgecolor='k', lw=0.3))
    ax.set_xlim(-0.2, p.L + 1.2); ax.set_ylim(-0.2, p.W + 0.2); ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f't = {t} s, {ok.sum()} inside', fontsize=10)
fig.suptitle('Evacuation with f = 0.2 pushers (red), door 1.2 m', fontsize=12)
fig.tight_layout()
os.makedirs('figures', exist_ok=True)
fig.savefig('figures/fig0_snapshots.png')
