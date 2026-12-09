# Pushers at a bottleneck

Social force simulation of a crowd evacuating a room through one door, where a
fraction **f** of the agents are "pushers": they want to walk faster
(desired speed β·v0) and largely ignore other people's personal space
(social repulsion α·A), while everyone else still keeps their distance from them.

Research question: does pushing pay off individually while slowing the crowd,
and above which pusher fraction f* do even the pushers get out later than they
would in a crowd where nobody pushes? How does f* depend on the door width?

Model: Helbing, Farkas & Vicsek, *Nature* 407, 487 (2000).

## Boundary conditions

Two set-ups are implemented: `run_evacuation` (closed room, everyone leaves once)
and `run_steady` (open boundary: agents that exit re-enter at the back with the
same type, so the number inside and the pusher fraction stay constant).

## Layout

| Path | What it does |
| --- | --- |
| `pedsim/model.py` | social force model, Numba-compiled integrator, one evacuation |
| `pedsim/runner.py` | parallel parameter sweeps |
| `scripts/run_faster_is_slower.py` | validation: total evacuation time vs desired speed, f = 0 |
| `scripts/run_main_sweep.py` | pusher fraction f x door width w (440 runs) |
| `scripts/run_aggressiveness.py` | pusher speed ratio β and repulsion ratio α (240 runs) |
| `scripts/run_steady_sweep.py` | **main experiment**: open boundary with re-injection (steady state, f fixed), f x w |
| `scripts/analyze_steady.py` | steady-state figures 7-9, f*, tests -> `results/summary_steady.txt` |
| `scripts/run_steady_extra.py`, `scripts/analyze_steady_extra.py` | steady state: pusher aggressiveness and N = 300 check (fig 10) |
| `scripts/run_checks.py` | time-step and system-size checks |
| `scripts/analyze.py` | all figures, f*, tail exponents, hypothesis tests -> `results/summary.txt` |
| `scripts/snapshots.py` | snapshots of one evacuation |
| `scripts/run_all.sh` | everything, in order |

## Run

```bash
pip install -r requirements.txt
bash scripts/run_all.sh          # ~45 min on 4 cores
```

Default parameters: N = 150, room 12 m x 10 m, A = 2000 N, B = 0.08 m,
k = 1.2e5 kg/s^2, kappa = 2.4e5 kg/(m s), tau = 0.5 s, m = 80 kg,
radii 0.25-0.35 m, v0 = 1.5 m/s, β = 2, α = 0.3, dt = 1 ms.

## Tools

Python 3, NumPy, Numba, SciPy, Matplotlib.

The simulation and analysis code, the theory notes and the report draft were
developed with the help of Claude (Anthropic), an AI assistant. All code,
results and text were reviewed by the author.

## Report

The LaTeX draft of the report is in `report/` (figures are read from `../figures` via graphicspath).
