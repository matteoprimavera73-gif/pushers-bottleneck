"""Parallel parameter sweeps. Each run is summarised and per-agent data kept."""
import os
import itertools
import numpy as np
from multiprocessing import Pool
from .model import SimParams, run_evacuation


def _one(args):
    kw, seed = args
    p = SimParams(**kw)
    o = run_evacuation(p, seed)
    et = o['exit_time'].copy()
    censored = et < 0
    et[censored] = p.tmax
    return dict(params=kw, seed=seed, exit_time=et, censored=censored,
                is_pusher=o['is_pusher'], dist0=o['dist0'],
                press_normal=float(np.mean(o['press_normal'])) if len(o['press_normal']) else np.nan,
                press_pusher=float(np.mean(o['press_pusher'][o['press_pusher'] > 0])) if np.any(o['press_pusher'] > 0) else np.nan)


def sweep(grid: dict, seeds, base=None, processes=None):
    """grid: {param_name: list_of_values}. Returns list of run records."""
    base = base or {}
    keys = list(grid)
    jobs = []
    for vals in itertools.product(*[grid[k] for k in keys]):
        kw = dict(base, **dict(zip(keys, vals)))
        for s in seeds:
            jobs.append((kw, s))
    with Pool(processes or os.cpu_count()) as pool:
        recs = pool.map(_one, jobs, chunksize=1)
    return recs


def save(recs, path):
    np.save(path, np.array(recs, dtype=object), allow_pickle=True)


def load(path):
    return list(np.load(path, allow_pickle=True))


def _one_steady(args):
    from .model import run_steady
    kw, seed, t_run, t_warm = args
    o = run_steady(SimParams(**kw), seed, t_run, t_warm)
    o.update(params=kw, seed=seed)
    return o


def sweep_steady(grid: dict, seeds, base=None, t_run=400.0, t_warm=100.0,
                 processes=None):
    base = base or {}
    keys = list(grid)
    jobs = []
    for vals in itertools.product(*[grid[k] for k in keys]):
        kw = dict(base, **dict(zip(keys, vals)))
        for s in seeds:
            jobs.append((kw, s, t_run, t_warm))
    with Pool(processes or os.cpu_count()) as pool:
        return pool.map(_one_steady, jobs, chunksize=1)
