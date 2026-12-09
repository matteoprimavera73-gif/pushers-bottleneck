"""
Social force model (Helbing, Farkas & Vicsek, Nature 407, 487 (2000)) for the
evacuation of a square room through a single door, with two agent types:

  * normal walkers : desired speed v0_n, social repulsion strength A
  * pushers        : desired speed v0_p = beta * v0_n, social repulsion alpha * A
                     (alpha < 1 -> they ignore other people's personal space;
                     the people around them still keep their full repulsion,
                     so the social interaction becomes one-sided)

Body (contact) forces and sliding friction are physical, so they are the same
for everyone and obey Newton's third law.

Equation of motion for agent i (mass m_i, radius r_i, position x_i, velocity v_i):

  m_i dv_i/dt = m_i (v0_i e_i - v_i)/tau                     driving force
              + sum_j [A_i exp((r_ij - d_ij)/B) + k g(r_ij - d_ij)] n_ij   social + body
              + sum_j kappa g(r_ij - d_ij) (dv^t_ji) t_ij              sliding friction
              + sum_W (same terms for walls)

with r_ij = r_i + r_j, d_ij = |x_i - x_j|, n_ij = (x_i - x_j)/d_ij, t_ij its
perpendicular, g(x) = x if x > 0 else 0.

Integration: semi-implicit (symplectic) Euler, dt = 1e-3 s by default.
"""
from dataclasses import dataclass, asdict
import numpy as np
from numba import njit


@dataclass
class SimParams:
    N: int = 150             # number of pedestrians
    L: float = 12.0          # room length (x), door is in the wall at x = L  [m]
    W: float = 10.0          # room width (y)  [m]
    door: float = 1.0        # door width  [m]
    f: float = 0.0           # fraction of pushers  (control parameter 1)
    v0_n: float = 1.5        # desired speed of normal walkers  [m/s]
    beta: float = 2.0        # pushers' desired-speed multiplier (v0_p = beta v0_n)
    alpha: float = 0.3       # pushers' social-repulsion multiplier (A_p = alpha A)
    A: float = 2000.0        # social repulsion strength [N]
    B: float = 0.08          # social repulsion range [m]
    k: float = 1.2e5         # body compression coefficient [kg/s^2]
    kappa: float = 2.4e5     # sliding friction coefficient [kg/(m s)]
    tau: float = 0.5         # relaxation time [s]
    mass: float = 80.0       # [kg]
    rmin: float = 0.25       # radius range [m]
    rmax: float = 0.35
    dt: float = 1e-3         # time step [s]
    tmax: float = 300.0      # max simulated time [s]
    sample_every: float = 0.1  # how often to sample pressure [s]

    def asdict(self):
        return asdict(self)


@njit(cache=True)
def _seg_dist(px, py, ax, ay, bx, by):
    """Distance and unit normal (pointing from segment to point) point->segment."""
    abx = bx - ax
    aby = by - ay
    l2 = abx * abx + aby * aby
    t = ((px - ax) * abx + (py - ay) * aby) / l2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    cx = ax + t * abx
    cy = ay + t * aby
    dx = px - cx
    dy = py - cy
    d = np.sqrt(dx * dx + dy * dy)
    if d > 1e-12:
        return d, dx / d, dy / d
    return d, 1.0, 0.0


@njit(cache=True)
def _forces(pos, vel, rad, v0, Asoc, inside, walls, tx, ty,
            A, B, k, kappa, tau, mass, acc, press):
    N = pos.shape[0]
    for i in range(N):
        acc[i, 0] = 0.0
        acc[i, 1] = 0.0
        press[i] = 0.0
    for i in range(N):
        if inside[i] == 0:
            continue
        # driving force toward a point just beyond the door centre
        ex = tx - pos[i, 0]
        ey = ty - pos[i, 1]
        en = np.sqrt(ex * ex + ey * ey)
        ex /= en
        ey /= en
        fx = mass * (v0[i] * ex - vel[i, 0]) / tau
        fy = mass * (v0[i] * ey - vel[i, 1]) / tau
        # pair interactions
        for j in range(N):
            if j == i or inside[j] == 0:
                continue
            dx = pos[i, 0] - pos[j, 0]
            dy = pos[i, 1] - pos[j, 1]
            d2 = dx * dx + dy * dy
            if d2 > 4.0:          # 2 m cut-off: exp(-(2-0.7)/0.08) ~ 1e-7
                continue
            d = np.sqrt(d2)
            nx = dx / d
            ny = dy / d
            rij = rad[i] + rad[j]
            ov = rij - d
            fn = Asoc[i] * np.exp(ov / B)        # social: depends on i's attitude
            if ov > 0.0:
                fc = k * ov                      # body force (symmetric)
                fn += fc
                press[i] += fc
                tx_ = -ny
                ty_ = nx
                dvt = (vel[j, 0] - vel[i, 0]) * tx_ + (vel[j, 1] - vel[i, 1]) * ty_
                fx += kappa * ov * dvt * tx_
                fy += kappa * ov * dvt * ty_
            fx += fn * nx
            fy += fn * ny
        # walls (segments)
        for w in range(walls.shape[0]):
            d, nx, ny = _seg_dist(pos[i, 0], pos[i, 1], walls[w, 0], walls[w, 1],
                                  walls[w, 2], walls[w, 3])
            if d > 2.0:
                continue
            ov = rad[i] - d
            fn = A * np.exp(ov / B)
            if ov > 0.0:
                fc = k * ov
                fn += fc
                press[i] += fc
                tx_ = -ny
                ty_ = nx
                vt = vel[i, 0] * tx_ + vel[i, 1] * ty_
                fx -= kappa * ov * vt * tx_
                fy -= kappa * ov * vt * ty_
            fx += fn * nx
            fy += fn * ny
        acc[i, 0] = fx / mass
        acc[i, 1] = fy / mass
        press[i] /= (2.0 * np.pi * rad[i])     # N per metre of body perimeter


@njit(cache=True)
def _integrate(pos, vel, rad, v0, Asoc, walls, tx, ty, L, A, B, k, kappa, tau,
               mass, dt, nsteps, sample_stride, is_pusher, exit_time,
               press_n_sum, press_p_sum, press_cnt, record, pos_hist):
    N = pos.shape[0]
    inside = np.ones(N, dtype=np.int64)
    acc = np.zeros((N, 2))
    press = np.zeros(N)
    n_in = N
    s = 0
    for step in range(nsteps):
        _forces(pos, vel, rad, v0, Asoc, inside, walls, tx, ty,
                A, B, k, kappa, tau, mass, acc, press)
        t = (step + 1) * dt
        for i in range(N):
            if inside[i] == 0:
                continue
            vel[i, 0] += acc[i, 0] * dt
            vel[i, 1] += acc[i, 1] * dt
            pos[i, 0] += vel[i, 0] * dt
            pos[i, 1] += vel[i, 1] * dt
            if exit_time[i] < 0.0 and pos[i, 0] > L:
                exit_time[i] = t
            if pos[i, 0] > L + 1.0:   # walked away from the door: remove
                inside[i] = 0
                n_in -= 1
        if step % sample_stride == 0:
            # mean body pressure on agents still inside the room, by type
            sn = 0.0
            sp = 0.0
            cn = 0
            cp = 0
            for i in range(N):
                if inside[i] == 1 and pos[i, 0] < L:
                    if is_pusher[i]:
                        sp += press[i]
                        cp += 1
                    else:
                        sn += press[i]
                        cn += 1
            if cn > 0:
                press_n_sum[s] = sn / cn
            if cp > 0:
                press_p_sum[s] = sp / cp
            press_cnt[s] = n_in
            if record:
                for i in range(N):
                    pos_hist[s, i, 0] = pos[i, 0] if inside[i] == 1 else np.nan
                    pos_hist[s, i, 1] = pos[i, 1] if inside[i] == 1 else np.nan
            s += 1
        if n_in == 0:
            break
    return s


def make_walls(L, W, door):
    y1 = W / 2 - door / 2
    y2 = W / 2 + door / 2
    return np.array([
        [0.0, 0.0, L, 0.0],      # bottom
        [0.0, W, L, W],          # top
        [0.0, 0.0, 0.0, W],      # back
        [L, 0.0, L, y1],         # front wall, below door
        [L, y2, L, W],           # front wall, above door
    ])


def initial_positions(rng, N, L, W, rad, margin=0.5):
    """Random sequential placement without overlap."""
    pos = np.zeros((N, 2))
    for i in range(N):
        for _ in range(100000):
            x = rng.uniform(margin, L - margin)
            y = rng.uniform(margin, W - margin)
            if i == 0:
                break
            d = np.hypot(pos[:i, 0] - x, pos[:i, 1] - y)
            if np.all(d > rad[:i] + rad[i] + 0.02):
                break
        else:
            raise RuntimeError("could not place agents; lower N")
        pos[i] = (x, y)
    return pos


def run_evacuation(p: SimParams, seed: int = 0, return_state=False,
                   record=False):
    """Run one evacuation. Returns a dict with per-agent exit times and type."""
    rng = np.random.default_rng(seed)
    rad = rng.uniform(p.rmin, p.rmax, p.N)
    pos = initial_positions(rng, p.N, p.L, p.W, rad)
    n_push = int(round(p.f * p.N))
    is_pusher = np.zeros(p.N, dtype=np.bool_)
    is_pusher[rng.choice(p.N, n_push, replace=False)] = True
    v0 = np.where(is_pusher, p.beta * p.v0_n, p.v0_n).astype(float)
    Asoc = np.where(is_pusher, p.alpha * p.A, p.A).astype(float)
    vel = np.zeros((p.N, 2))
    walls = make_walls(p.L, p.W, p.door)
    # initial distance to the door centre (used to normalise exit times)
    dist0 = np.hypot(p.L - pos[:, 0], p.W / 2 - pos[:, 1])
    pos0 = pos.copy()
    nsteps = int(p.tmax / p.dt)
    stride = max(1, int(round(p.sample_every / p.dt)))
    nsamp = nsteps // stride + 2
    exit_time = -np.ones(p.N)
    pn = np.zeros(nsamp)
    pp = np.zeros(nsamp)
    pc = np.zeros(nsamp, dtype=np.int64)
    pos_hist = np.zeros((nsamp, p.N, 2)) if record else np.zeros((1, 1, 2))
    s = _integrate(pos, vel, rad, v0, Asoc, walls, p.L + 1.0, p.W / 2, p.L,
                   p.A, p.B, p.k, p.kappa, p.tau, p.mass, p.dt, nsteps, stride,
                   is_pusher, exit_time, pn, pp, pc, record, pos_hist)
    out = dict(exit_time=exit_time, is_pusher=is_pusher, dist0=dist0,
               radius=rad, press_normal=pn[:s], press_pusher=pp[:s],
               n_inside=pc[:s], sample_dt=stride * p.dt)
    if record:
        out['pos_hist'] = pos_hist[:s]
    if return_state:
        out.update(pos0=pos0, pos_final=pos)
    return out


# ---------------------------------------------------------------------------
# Open boundary with re-injection ("recycling"): steady state at fixed f
# ---------------------------------------------------------------------------
@njit(cache=True)
def _integrate_recycle(pos, vel, rad, v0, Asoc, walls, tx, ty, L, W, A, B, k,
                       kappa, tau, mass, dt, nsteps, sample_stride, is_pusher,
                       seed, inj_x0, inj_x1, pass_t, pass_id, pass_transit,
                       press_n, press_p):
    """Agents that walk 1 m past the door are re-injected at the back of the
    room (x in [inj_x0, inj_x1]) with zero velocity, keeping their type.
    Every door crossing is recorded as a passage (time, agent, transit time
    since the agent's last injection)."""
    np.random.seed(seed)
    N = pos.shape[0]
    inside = np.ones(N, dtype=np.int64)
    crossed = np.zeros(N, dtype=np.int64)
    t_enter = np.zeros(N)
    acc = np.zeros((N, 2))
    press = np.zeros(N)
    npass = 0
    s = 0
    maxpass = pass_t.shape[0]
    for step in range(nsteps):
        _forces(pos, vel, rad, v0, Asoc, inside, walls, tx, ty,
                A, B, k, kappa, tau, mass, acc, press)
        t = (step + 1) * dt
        for i in range(N):
            if inside[i] == 0:
                # waiting to be re-injected: try a few random spots
                for _ in range(10):
                    x = inj_x0 + (inj_x1 - inj_x0) * np.random.random()
                    y = rad[i] + 0.05 + (W - 2 * rad[i] - 0.1) * np.random.random()
                    ok = True
                    for j in range(N):
                        if inside[j] == 1:
                            dx = pos[j, 0] - x
                            dy = pos[j, 1] - y
                            if dx * dx + dy * dy < (rad[i] + rad[j] + 0.05) ** 2:
                                ok = False
                                break
                    if ok:
                        pos[i, 0] = x
                        pos[i, 1] = y
                        vel[i, 0] = 0.0
                        vel[i, 1] = 0.0
                        inside[i] = 1
                        crossed[i] = 0
                        t_enter[i] = t
                        break
                continue
            vel[i, 0] += acc[i, 0] * dt
            vel[i, 1] += acc[i, 1] * dt
            pos[i, 0] += vel[i, 0] * dt
            pos[i, 1] += vel[i, 1] * dt
            if crossed[i] == 0 and pos[i, 0] > L:
                crossed[i] = 1
                if npass < maxpass:
                    pass_t[npass] = t
                    pass_id[npass] = i
                    pass_transit[npass] = t - t_enter[i]
                    npass += 1
            if pos[i, 0] > L + 1.0:
                inside[i] = 0
        if step % sample_stride == 0:
            sn = 0.0
            sp = 0.0
            cn = 0
            cp = 0
            for i in range(N):
                if inside[i] == 1 and pos[i, 0] < L:
                    if is_pusher[i]:
                        sp += press[i]
                        cp += 1
                    else:
                        sn += press[i]
                        cn += 1
            press_n[s] = sn / cn if cn > 0 else np.nan
            press_p[s] = sp / cp if cp > 0 else np.nan
            s += 1
    return npass, s


def run_steady(p: SimParams, seed: int = 0, t_run: float = 400.0,
               t_warm: float = 100.0):
    """Open-boundary run: N agents always in the room, f fixed in time.
    Statistics use only passages after the warm-up time t_warm."""
    rng = np.random.default_rng(seed)
    rad = rng.uniform(p.rmin, p.rmax, p.N)
    pos = initial_positions(rng, p.N, p.L, p.W, rad)
    n_push = int(round(p.f * p.N))
    is_pusher = np.zeros(p.N, dtype=np.bool_)
    is_pusher[rng.choice(p.N, n_push, replace=False)] = True
    v0 = np.where(is_pusher, p.beta * p.v0_n, p.v0_n).astype(float)
    Asoc = np.where(is_pusher, p.alpha * p.A, p.A).astype(float)
    vel = np.zeros((p.N, 2))
    walls = make_walls(p.L, p.W, p.door)
    nsteps = int(t_run / p.dt)
    stride = max(1, int(round(p.sample_every / p.dt)))
    maxpass = 50000
    pt = np.zeros(maxpass)
    pid = np.zeros(maxpass, dtype=np.int64)
    ptr = np.zeros(maxpass)
    pn = np.zeros(nsteps // stride + 2)
    pp = np.zeros(nsteps // stride + 2)
    npass, s = _integrate_recycle(pos, vel, rad, v0, Asoc, walls, p.L + 1.0,
                                  p.W / 2, p.L, p.W, p.A, p.B, p.k, p.kappa,
                                  p.tau, p.mass, p.dt, nsteps, stride,
                                  is_pusher, int(seed) + 12345, 0.4, 2.0,
                                  pt, pid, ptr, pn, pp)
    pt, pid, ptr = pt[:npass], pid[:npass], ptr[:npass]
    tsamp = np.arange(s) * stride * p.dt
    keep = pt > t_warm
    return dict(pass_time=pt[keep], pass_pusher=is_pusher[pid[keep]],
                transit=ptr[keep], t_window=t_run - t_warm,
                press_normal=float(np.nanmean(pn[:s][tsamp > t_warm])),
                press_pusher=float(np.nanmean(pp[:s][tsamp > t_warm])) if n_push else np.nan)
