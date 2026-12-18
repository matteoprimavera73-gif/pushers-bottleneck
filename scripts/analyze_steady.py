"""Analysis of the open-boundary (steady state) sweep -> figures/fig7-9, results/summary_steady.txt"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.dpi': 130})
GREY, BLUE, RED = '#6b6b6b', '#1f5fbf', '#c0392b'
OUT = []
def log(*a):
    s = ' '.join(str(x) for x in a); print(s); OUT.append(s)

def ms(x):
    x = np.asarray([v for v in x if np.isfinite(v)])
    return (x.mean(), x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else (np.nan, np.nan)

def hill(g, tmin=1.0):
    g = g[g > tmin]
    if len(g) < 30:
        return np.nan, np.nan, len(g)
    a = 1 + len(g) / np.sum(np.log(g / tmin))
    return a, (a - 1) / np.sqrt(len(g)), len(g)

recs = list(np.load('results/steady_sweep.npy', allow_pickle=True))
rows = []
for r in recs:
    tr, ip = r['transit'], r['pass_pusher']
    rows.append(dict(door=r['params']['door'], f=r['params']['f'], seed=r['seed'],
                     Tp=tr[ip].mean() if ip.any() else np.nan,
                     Tn=tr[~ip].mean() if (~ip).any() else np.nan,
                     T=tr.mean() if len(tr) else np.nan,
                     J=len(tr) / r['t_window'], gaps=np.diff(np.sort(r['pass_time'])),
                     Pn=r['press_normal']))
doors = sorted(set(r['door'] for r in rows)); fs = sorted(set(r['f'] for r in rows))
g = {}
for r in rows:
    g.setdefault((r['door'], r['f']), []).append(r)

def fstar(w, rng=np.random.default_rng(0), nb=2000):
    fi = [f for f in fs if f > 0]
    def cross(tp, t0):
        for k in range(len(fi)):
            if tp[k] >= t0:
                if k == 0:
                    return 0.0
                y1, y2 = tp[k-1] - t0, tp[k] - t0
                return fi[k-1] + (fi[k] - fi[k-1]) * (-y1) / (y2 - y1)
        return np.nan
    est = cross([np.mean([r['Tp'] for r in g[(w, f)]]) for f in fi], np.mean([r['T'] for r in g[(w, 0.0)]]))
    b = []
    for _ in range(nb):
        t0 = np.mean(rng.choice([r['T'] for r in g[(w, 0.0)]], len(g[(w, 0.0)])))
        b.append(cross([np.mean(rng.choice([r['Tp'] for r in g[(w, f)]], len(g[(w, f)]))) for f in fi], t0))
    return est, np.nanstd(b)

log('== Steady state (open boundary, re-injection), N = 150 inside, 240 s window ==')
fig, axs = plt.subplots(2, len(doors), figsize=(4 * len(doors), 6.6), sharex=True,
                        gridspec_kw={'height_ratios': [1.6, 1]})
axes, gaxes = axs[0], axs[1]
FS = {}
for ax, gax, w in zip(axes, gaxes, doors):
    Tp = [ms([r['Tp'] for r in g[(w, f)]]) for f in fs]
    Tn = [ms([r['Tn'] for r in g[(w, f)]]) for f in fs]
    Ta = [ms([r['T'] for r in g[(w, f)]]) for f in fs]
    J = [ms([r['J'] for r in g[(w, f)]]) for f in fs]
    T0 = Ta[0][0]
    ax.axhline(T0, color=GREY, ls='--', lw=1)
    ax.text(fs[-1], T0, 'nobody pushes', color=GREY, ha='right', va='bottom', fontsize=9)
    ax.errorbar(fs, [a for a, _ in Tn], [b for _, b in Tn], color=GREY, marker='s', ms=4, capsize=2, label='normal walkers')
    ax.errorbar(fs, [a for a, _ in Tp], [b for _, b in Tp], color=RED, marker='o', ms=4, capsize=2, label='pushers')
    FS[w] = fstar(w)
    if np.isfinite(FS[w][0]):
        ax.axvline(FS[w][0], color=RED, lw=0.8, ls=':')
        ax.text(FS[w][0], ax.get_ylim()[0], f' f* = {FS[w][0]:.2f}', color=RED, fontsize=9, va='bottom')
    ax.set_title(f'door {w} m', fontsize=11)
    # pusher gain relative to the polite crowd: crosses zero at f*
    fi = [f for f in fs if f > 0]
    G = [(T0 - a) / T0 for (a, _), f in zip(Tp, fs) if f > 0]
    Ge = [b / T0 for (_, b), f in zip(Tp, fs) if f > 0]
    gax.axhline(0, color=GREY, lw=1)
    gax.fill_between([0, 1], 0, 1, color=RED, alpha=0.05, lw=0)
    gax.errorbar(fi, G, Ge, color=RED, marker='o', ms=4, capsize=2)
    gax.set_ylim(min(G) - 0.1, max(G) + 0.1); gax.set_xlim(-0.03, 1.03)
    if np.isfinite(FS[w][0]):
        gax.axvline(FS[w][0], color=RED, lw=0.8, ls=':')
        gax.plot([FS[w][0]], [0], 'o', mfc='white', mec=RED, ms=7, zorder=5)
    gax.text(0.98, 0.95, 'pushing pays', transform=gax.transAxes, ha='right', va='top', fontsize=8, color=GREY)
    gax.text(0.03, 0.05, 'pushing costs', transform=gax.transAxes, ha='left', va='bottom', fontsize=8, color=GREY)
    gax.set_xlabel('fraction of pushers f')
    for f, a, b, c, j in zip(fs, Tp, Tn, Ta, J):
        log(f'w={w} f={f:4.2f}  Tp={a[0]:6.1f}+-{a[1]:4.1f}  Tn={b[0]:6.1f}+-{b[1]:4.1f}  T={c[0]:6.1f}+-{c[1]:4.1f}  J={j[0]:5.2f}+-{j[1]:4.2f}  N/J={150/j[0]:6.1f}')
axes[0].set_ylabel('mean passage time (s)'); axes[0].legend(frameon=False, fontsize=9)
gaxes[0].set_ylabel('pusher gain (T_0 - T_p) / T_0')
fig.suptitle('Steady state with re-injection: the pusher gain crosses zero at f*', fontsize=12)
fig.tight_layout(); fig.savefig('figures/fig7_steady_passage_times.png')

log('\n== f* steady state ==')
for w in doors:
    log(f'w={w}: f* = {FS[w][0]:.3f} +- {FS[w][1]:.3f}')

# compare with evacuation f*
evac = {}
if os.path.exists('results/summary.txt'):
    for line in open('results/summary.txt'):
        if line.startswith('w=') and 'f* =' in line:
            w = float(line.split(':')[0][2:]); v = line.split('f* =')[1].split('+-')
            evac[w] = (float(v[0]), float(v[1]))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
a1.errorbar(doors, [FS[w][0] for w in doors], [FS[w][1] for w in doors], color=BLUE, marker='o', capsize=3, label='steady state (re-injection)')
if evac:
    ws = sorted(evac)
    a1.errorbar(ws, [evac[w][0] for w in ws], [evac[w][1] for w in ws], color=GREY, marker='s', capsize=3, label='evacuation')
a1.set_xlabel('door width w (m)'); a1.set_ylabel('critical pusher fraction f*')
a1.set_title('f* grows with door width in both set-ups', fontsize=11); a1.legend(frameon=False, fontsize=9)
for w, s in zip(doors, [0.35, 0.55, 0.75, 1.0]):
    J = [ms([r['J'] for r in g[(w, f)]]) for f in fs]
    a2.errorbar(fs, [a for a, _ in J], [b for _, b in J], color=BLUE, alpha=s, marker='o', ms=4, capsize=2, label=f'w = {w} m')
a2.set_xlabel('fraction of pushers f'); a2.set_ylabel('steady flow J (1/s)'); a2.set_ylim(0, None)
a2.set_title('Steady flow through the door falls with f', fontsize=11); a2.legend(frameon=False, fontsize=9, ncol=2)
fig.tight_layout(); fig.savefig('figures/fig8_steady_fstar_flow.png')

log('\n== Steady state: Hill alpha (gaps > 1 s), clog fraction ==')
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
w = 1.2
for f, c in zip([0.0, 0.2, 0.5, 1.0], plt.cm.Blues(np.linspace(0.4, 1, 4))):
    gp = np.sort(np.concatenate([r['gaps'] for r in g[(w, f)]])); gp = gp[gp > 0]
    a1.loglog(gp, 1 - np.arange(len(gp)) / len(gp), color=c, label=f'f = {f}')
a1.set_xlabel('time gap between exits Δt (s)'); a1.set_ylabel('P(Δt > t)')
a1.set_title(f'Time-gap survival, steady state, door {w} m', fontsize=11); a1.legend(frameon=False, fontsize=9)
for wd, s in zip(doors, [0.35, 0.55, 0.75, 1.0]):
    al = []
    for f in fs:
        gp = np.concatenate([r['gaps'] for r in g[(wd, f)]])
        a, e, n = hill(gp)
        al.append((a, e))
        log(f'w={wd} f={f:4.2f} alpha={a:5.2f}+-{e:4.2f} (n={n}) clog fraction={gp[gp > 1].sum() / gp.sum():5.3f}')
    a2.errorbar(fs, [a for a, _ in al], [b for _, b in al], color=BLUE, alpha=s, marker='o', ms=4, capsize=2, label=f'w = {wd} m')
a2.axhline(2, color=GREY, ls='--', lw=1); a2.text(0, 2, ' α = 2', color=GREY, fontsize=9, va='bottom')
a2.set_xlabel('fraction of pushers f'); a2.set_ylabel('tail exponent α'); a2.set_ylim(1.5, 6)
a2.set_title('Clog tails get heavier with f', fontsize=11); a2.legend(frameon=False, fontsize=9, ncol=2)
fig.tight_layout(); fig.savefig('figures/fig9_steady_time_gaps.png')

log('\n== Tests of H0 (steady state) ==')
for w in doors:
    sub = [r for r in rows if r['door'] == w and 0 < r['f'] < 1]
    d = np.array([r['Tn'] - r['Tp'] for r in sub]); tt = stats.ttest_1samp(d, 0)
    sub2 = [r for r in rows if r['door'] == w]
    lr = stats.linregress([r['f'] for r in sub2], [r['T'] for r in sub2])
    log(f'w={w}: mean(Tn-Tp)={d.mean():.1f} s (p={tt.pvalue:.1e}, n={len(d)}); slope dT/df={lr.slope:.1f} s (p={lr.pvalue:.1e})')
open('results/summary_steady.txt', 'w').write('\n'.join(OUT) + '\n')
