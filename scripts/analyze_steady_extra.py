"""Steady-state aggressiveness (beta, alpha) and N = 300 check -> figures/fig10, results/summary_steady_extra.txt"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 130})
GREY, RED = '#6b6b6b', '#c0392b'
OUT = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); OUT.append(s)

def stats_of(r):
    tr, ip = r['transit'], r['pass_pusher']
    return dict(f=r['params']['f'], beta=r['params'].get('beta', 2.0), alpha=r['params'].get('alpha', 0.3),
                N=r['params'].get('N', 150), door=r['params']['door'],
                Tp=tr[ip].mean() if ip.any() else np.nan, T=tr.mean(), J=len(tr) / r['t_window'],
                Tn=tr[~ip].mean() if (~ip).any() else np.nan)

ag = [stats_of(r) for r in np.load('results/steady_aggressiveness.npy', allow_pickle=True)]
base = [stats_of(r) for r in np.load('results/steady_sweep.npy', allow_pickle=True)]
base = [r for r in base if r['door'] == 1.2 and r['f'] in (0.0, 0.1, 0.2, 0.3, 0.5)]
rows = ag + base   # base = beta 2, alpha 0.3

def curve(sel):
    fs = sorted(set(r['f'] for r in sel))
    T0 = np.mean([r['T'] for r in sel if r['f'] == 0.0])
    out = []
    for f in fs:
        if f == 0: continue
        x = np.array([r['Tp'] for r in sel if r['f'] == f]) / T0
        out.append((f, x.mean(), x.std(ddof=1) / np.sqrt(len(x))))
    return out

def cross(c):
    for k in range(len(c)):
        if c[k][1] >= 1:
            if k == 0: return 0.0
            (f1, y1, _), (f2, y2, _) = c[k-1], c[k]
            return f1 + (f2 - f1) * (1 - y1) / (y2 - y1)
    return np.nan

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
log('== Steady state, door 1.2 m: Tp/T0 ==')
for ax, key, vals, other, fixed in [(axes[0], 'beta', [1.33, 2.0, 2.67], 'alpha', 0.3),
                                    (axes[1], 'alpha', [0.1, 0.3, 1.0], 'beta', 2.0)]:
    for v, s in zip(vals, [0.4, 0.7, 1.0]):
        sel = [r for r in rows if r[key] == v and r[other] == fixed]
        c = curve(sel)
        ax.errorbar([a for a, _, _ in c], [b for _, b, _ in c], [e for _, _, e in c], color=RED, alpha=s, marker='o', ms=4, capsize=2,
                    label=f'{"β" if key == "beta" else "α_p"} = {v}')
        log(f'{key}={v}: ' + '  '.join(f'f={a}:{b:.2f}' for a, b, _ in c) + f'   f*={cross(c):.2f}')
    ax.axhline(1, color=GREY, ls='--', lw=1)
    ax.text(0.5, 1, 'nobody pushes', color=GREY, fontsize=9, ha='right', va='bottom')
    ax.set_xlabel('fraction of pushers f'); ax.set_ylabel('pusher passage time / T_0')
    ax.legend(frameon=False, fontsize=9)
axes[0].set_title('Speed ratio β (α_p = 0.3): small effect on f*', fontsize=10)
axes[1].set_title('Repulsion ratio α_p (β = 2): controls the dilemma', fontsize=10)
fig.tight_layout(); fig.savefig('figures/fig10_steady_aggressiveness.png')

nn = [stats_of(r) for r in np.load('results/steady_N300.npy', allow_pickle=True)]
log('\n== N = 300, room 16 x 14 m, door 1.2 m ==')
T0 = np.mean([r['T'] for r in nn if r['f'] == 0])
c = []
for f in sorted(set(r['f'] for r in nn)):
    s = [r for r in nn if r['f'] == f]
    tp = np.mean([r['Tp'] for r in s]) if f > 0 else np.nan
    log(f'f={f}: Tp={tp:.1f} Tn={np.nanmean([r["Tn"] for r in s]):.1f} J={np.mean([r["J"] for r in s]):.2f} Tp/T0={tp/T0:.2f}')
    if f > 0: c.append((f, tp / T0, 0))
log(f'f* (N=300) = {cross(c):.2f}')
open('results/summary_steady_extra.txt', 'w').write('\n'.join(OUT) + '\n')
