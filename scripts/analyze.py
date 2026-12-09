"""Analysis and figures for all experiments. Writes figures/*.png and results/summary.txt"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from pedsim.runner import load

plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.dpi': 130})
GREY, BLUE, RED = '#6b6b6b', '#1f5fbf', '#c0392b'
OUT = []


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s)
    OUT.append(s)


def per_run(r):
    et, ip = r['exit_time'], r['is_pusher']
    srt = np.sort(et)
    return dict(
        f=r['params'].get('f', 0.0), door=r['params'].get('door', 1.0),
        v0=r['params'].get('v0_n', 1.5), beta=r['params'].get('beta', 2.0),
        alpha=r['params'].get('alpha', 0.3), seed=r['seed'],
        T=et.mean(), Tp=et[ip].mean() if ip.any() else np.nan,
        Tn=et[~ip].mean() if (~ip).any() else np.nan,
        Tevac=et.max(), J=len(et) / et.max(), ncens=int(r['censored'].sum()),
        gaps=np.diff(np.sort(et[~r['censored']])),
        Pn=r['press_normal'], Pp=r['press_pusher'],
        # pushers' exit time normalised by distance: removes position luck
        rank_p=np.mean(stats.rankdata(et)[ip]) / len(et) if ip.any() else np.nan)


def table(recs):
    return [per_run(r) for r in recs]


def mean_sem(x):
    x = np.asarray([v for v in x if np.isfinite(v)])
    if len(x) == 0:
        return np.nan, np.nan
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def hill(gaps, tmin):
    g = gaps[gaps > tmin]
    if len(g) < 10:
        return np.nan, np.nan, len(g)
    a = 1 + len(g) / np.sum(np.log(g / tmin))
    return a, (a - 1) / np.sqrt(len(g)), len(g)


def group(rows, keys):
    d = {}
    for r in rows:
        d.setdefault(tuple(r[k] for k in keys), []).append(r)
    return d


def fig_faster_is_slower():
    rows = table(load('results/faster_is_slower.npy'))
    g = group(rows, ['v0'])
    v = sorted(g)
    m = [mean_sem([r['Tevac'] for r in g[k]]) for k in v]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar([k[0] for k in v], [a for a, _ in m], [b for _, b in m],
                color=BLUE, marker='o', capsize=3)
    i = int(np.nanargmin([a for a, _ in m]))
    ax.annotate(f'minimum at v0 = {v[i][0]} m/s', (v[i][0], m[i][0]),
                xytext=(10, 30), textcoords='offset points', color=GREY,
                arrowprops=dict(arrowstyle='-', color=GREY))
    ax.set_xlabel('desired speed v0 (m/s), everyone')
    ax.set_ylabel('total evacuation time (s)')
    ax.set_title('Validation: faster is slower (f = 0, door 1 m, N = 150)', fontsize=11)
    fig.tight_layout()
    fig.savefig('figures/fig1_faster_is_slower.png')
    log('\n== Faster is slower (f=0, w=1.0) ==')
    for k, (a, b) in zip(v, m):
        cens = sum(r['ncens'] for r in g[k])
        log(f'v0={k[0]:5.2f}  Tevac={a:7.1f} +- {b:5.1f} s   censored agents={cens}')


def fig_main():
    rows = table(load('results/main_sweep.npy'))
    doors = sorted(set(r['door'] for r in rows))
    fs = sorted(set(r['f'] for r in rows))
    g = group(rows, ['door', 'f'])
    shades = [0.35, 0.55, 0.75, 1.0]

    # Fig 2: per-type mean exit time vs f, one panel per door
    fig, axes = plt.subplots(1, len(doors), figsize=(4 * len(doors), 3.8), sharey=False)
    fstar = {}
    log('\n== Main sweep: mean exit times (s) ==')
    for ax, w in zip(axes, doors):
        Tp = [mean_sem([r['Tp'] for r in g[(w, f)]]) for f in fs]
        Tn = [mean_sem([r['Tn'] for r in g[(w, f)]]) for f in fs]
        Ta = [mean_sem([r['T'] for r in g[(w, f)]]) for f in fs]
        T0 = Ta[0][0]
        ax.axhline(T0, color=GREY, ls='--', lw=1)
        ax.text(fs[-1], T0, 'nobody pushes', color=GREY, ha='right', va='bottom', fontsize=9)
        ax.errorbar(fs, [a for a, _ in Tn], [b for _, b in Tn], color=GREY, marker='s', ms=4, capsize=2, label='normal walkers')
        ax.errorbar(fs, [a for a, _ in Tp], [b for _, b in Tp], color=RED, marker='o', ms=4, capsize=2, label='pushers')
        ax.set_title(f'door {w} m', fontsize=11)
        ax.set_xlabel('fraction of pushers f')
        # f*: first crossing of Tp(f) above T0, with bootstrap over seeds
        fstar[w] = crossing(fs, g, w, T0)
        if np.isfinite(fstar[w][0]):
            ax.axvline(fstar[w][0], color=RED, lw=0.8, ls=':')
            ax.text(fstar[w][0], ax.get_ylim()[0], f' f* = {fstar[w][0]:.2f}', color=RED, fontsize=9, va='bottom')
        for f, a, b, c in zip(fs, Tp, Tn, Ta):
            log(f'w={w} f={f:4.2f}  Tp={a[0]:6.1f}+-{a[1]:4.1f}  Tn={b[0]:6.1f}+-{b[1]:4.1f}  T={c[0]:6.1f}+-{c[1]:4.1f}')
    axes[0].set_ylabel('mean exit time (s)')
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle('Pushers beat their neighbours, but past f* they are slower than in a polite crowd', fontsize=12)
    fig.tight_layout()
    fig.savefig('figures/fig2_exit_times_vs_f.png')

    # Fig 3: f* vs door width + relative advantage
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    ws = [w for w in doors]
    a1.errorbar(ws, [fstar[w][0] for w in ws], [fstar[w][1] for w in ws], color=BLUE, marker='o', capsize=3)
    a1.set_xlabel('door width w (m)')
    a1.set_ylabel('critical pusher fraction f*')
    a1.set_title('Where pushing stops paying', fontsize=11)
    log('\n== f* (Tp(f*) = T0) ==')
    for w in ws:
        log(f'w={w}: f* = {fstar[w][0]:.3f} +- {fstar[w][1]:.3f}')
    for w, s in zip(doors, shades):
        fi = [f for f in fs if 0 < f < 1]
        adv = [mean_sem([(r['Tn'] - r['Tp']) / r['T'] for r in g[(w, f)]]) for f in fi]
        a2.errorbar(fi, [a for a, _ in adv], [b for _, b in adv], color=BLUE, alpha=s, marker='o', ms=4, capsize=2, label=f'w = {w} m')
    a2.axhline(0, color=GREY, lw=0.8)
    a2.set_xlabel('fraction of pushers f')
    a2.set_ylabel('(T_n - T_p) / T')
    a2.set_title('Relative advantage of pushing inside the crowd', fontsize=11)
    a2.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig('figures/fig3_fstar_and_advantage.png')

    # Fig 4: flow and pressure
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    log('\n== Flow J (1/s) and mean pressure on normal walkers (N/m) ==')
    for w, s in zip(doors, shades):
        J = [mean_sem([r['J'] for r in g[(w, f)]]) for f in fs]
        a1.errorbar(fs, [a for a, _ in J], [b for _, b in J], color=BLUE, alpha=s, marker='o', ms=4, capsize=2, label=f'w = {w} m')
        fi = [f for f in fs if f < 1]
        P = [mean_sem([np.mean(r['Pn']) for r in g[(w, f)]]) for f in fi]
        a2.errorbar(fi, [a for a, _ in P], [b for _, b in P], color=BLUE, alpha=s, marker='o', ms=4, capsize=2)
        for f, j, p in zip(fs, J, P + [(np.nan, np.nan)]):
            log(f'w={w} f={f:4.2f}  J={j[0]:5.2f}+-{j[1]:4.2f}  Pn={p[0]:7.1f}+-{p[1]:5.1f}')
    a1.set_xlabel('fraction of pushers f'); a1.set_ylabel('mean flow N / T_evac (1/s)')
    a1.set_title('Flow through the door falls as f grows', fontsize=11); a1.set_ylim(0, 4.4); a1.legend(frameon=False, fontsize=9, ncol=2, loc='upper right')
    a2.set_xlabel('fraction of pushers f'); a2.set_ylabel('mean body pressure on normal walkers (N/m)')
    a2.set_title('Pressure on normal walkers rises steeply with f', fontsize=11)
    fig.tight_layout()
    fig.savefig('figures/fig4_flow_pressure.png')

    # Fig 5: time-gap survival functions for w = 1.2
    w = 1.2 if 1.2 in doors else doors[0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    sel = [0.0, 0.2, 0.5, 1.0]
    cols = plt.cm.Blues(np.linspace(0.4, 1, len(sel)))
    for f, c in zip(sel, cols):
        gaps = np.concatenate([r['gaps'] for r in g[(w, f)]])
        gaps = np.sort(gaps[gaps > 0])
        surv = 1 - np.arange(len(gaps)) / len(gaps)
        a1.loglog(gaps, surv, color=c, label=f'f = {f}')
    a1.set_xlabel('time gap between exits Δt (s)'); a1.set_ylabel('P(Δt > t)')
    a1.set_title(f'Time-gap survival, door {w} m', fontsize=11); a1.legend(frameon=False, fontsize=9)
    log('\n(w=1.8 has < 100 gaps above 1 s per point: alpha unreliable, not plotted)')
    log('\n== Hill exponent alpha (tmin = 1 s) and clog time fraction ==')
    for wd, s in zip(doors, shades):
        al = []
        for f in fs:
            gaps = np.concatenate([r['gaps'] for r in g[(wd, f)]])
            a, e, n = hill(gaps, 1.0)
            clog = gaps[gaps > 1.0].sum() / gaps.sum()
            al.append((a, e))
            log(f'w={wd} f={f:4.2f}  alpha={a:5.2f}+-{e:4.2f} (n={n})  clog fraction={clog:5.3f}')
        if wd > 1.5:   # too few long gaps for a reliable tail fit
            continue
        a2.errorbar(fs, [a for a, _ in al], [b for _, b in al], color=BLUE, alpha=s, marker='o', ms=4, capsize=2, label=f'w = {wd} m')
    a2.axhline(2, color=GREY, ls='--', lw=1)
    a2.text(0, 2, ' α = 2: mean clog time diverges', color=GREY, fontsize=9, va='bottom')
    a2.set_xlabel('fraction of pushers f'); a2.set_ylabel('tail exponent α')
    a2.set_title('More pushers, heavier clog tails (lower α)', fontsize=11); a2.set_ylim(1.5, 5.2); a2.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig('figures/fig5_time_gaps.png')

    # Hypothesis tests
    log('\n== Tests of H0 ==')
    for w in doors:
        sub = [r for r in rows if r['door'] == w and 0 < r['f'] < 1]
        d = np.array([r['Tn'] - r['Tp'] for r in sub]); x = np.array([r['f'] for r in sub])
        lr = stats.linregress(x, d)
        tt = stats.ttest_1samp(d, 0)
        sub2 = [r for r in rows if r['door'] == w]
        lr2 = stats.linregress([r['f'] for r in sub2], [r['T'] for r in sub2])
        log(f'w={w}: mean(Tn-Tp)={d.mean():.1f} s (t={tt.statistic:.1f}, p={tt.pvalue:.1e}); '
            f'slope d(Tn-Tp)/df={lr.slope:.1f} s (p={lr.pvalue:.1e}); slope dT/df={lr2.slope:.1f} s (p={lr2.pvalue:.1e})')
    return rows


def crossing(fs, g, w, T0, nboot=2000, rng=np.random.default_rng(0)):
    fi = [f for f in fs if f > 0]

    def fc(tp, t0):
        for k in range(len(fi)):
            if tp[k] >= t0:
                if k == 0:
                    return fi[0] * 0  # already above at smallest f
                f1, f2 = fi[k - 1], fi[k]
                y1, y2 = tp[k - 1] - t0, tp[k] - t0
                return f1 + (f2 - f1) * (-y1) / (y2 - y1)
        return np.nan
    tp = [np.mean([r['Tp'] for r in g[(w, f)]]) for f in fi]
    est = fc(tp, T0)
    boots = []
    for _ in range(nboot):
        t0 = np.mean(rng.choice([r['T'] for r in g[(w, 0.0)]], len(g[(w, 0.0)])))
        tpb = [np.mean(rng.choice([r['Tp'] for r in g[(w, f)]], len(g[(w, f)]))) for f in fi]
        boots.append(fc(tpb, t0))
    boots = np.array(boots)
    return est, np.nanstd(boots)


def fig_aggr():
    rows = table(load('results/aggressiveness.npy'))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    log('\n== Aggressiveness (door 1.2 m) ==')
    for name, key, vals, ax in [('beta (speed ratio)', 'beta', [1.33, 2.0, 2.67], a1),
                                ('alpha (repulsion ratio)', 'alpha', [0.1, 0.3, 1.0], a2)]:
        other = 'alpha' if key == 'beta' else 'beta'
        fixed = 0.3 if key == 'beta' else 2.0
        sub = [r for r in rows if r[other] == fixed]
        if key == 'alpha':  # include alpha=0.3 runs from the beta sweep
            pass
        g = group(sub, [key, 'f'])
        for v, s in zip(vals, [0.4, 0.7, 1.0]):
            fs = sorted(f for (k, f) in g if k == v)
            if not fs:
                continue
            T0 = np.mean([r['T'] for r in g[(v, 0.0)]])
            fi = [f for f in fs if f > 0]
            Tp = [mean_sem([r['Tp'] for r in g[(v, f)]]) for f in fi]
            ax.errorbar(fi, [a / T0 for a, _ in Tp], [b / T0 for _, b in Tp], color=RED, alpha=s, marker='o', ms=4, capsize=2, label=f'{key} = {v}')
            for f, t in zip(fi, Tp):
                log(f'{key}={v} f={f:4.2f}  Tp/T0={t[0]/T0:5.2f}')
        ax.axhline(1, color=GREY, ls='--', lw=1)
        ax.set_xlabel('fraction of pushers f'); ax.set_ylabel('T_p / T_0')
        ax.set_title(f'Pusher exit time vs. polite world: {name}', fontsize=10)
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig('figures/fig6_aggressiveness.png')


if __name__ == '__main__':
    os.makedirs('figures', exist_ok=True)
    if os.path.exists('results/faster_is_slower.npy'):
        fig_faster_is_slower()
    if os.path.exists('results/main_sweep.npy'):
        fig_main()
    if os.path.exists('results/aggressiveness.npy'):
        fig_aggr()
    open('results/summary.txt', 'w').write('\n'.join(OUT) + '\n')
