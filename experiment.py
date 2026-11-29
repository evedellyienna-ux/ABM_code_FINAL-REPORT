import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from litter_swarm import Config, Robot, run_headless

N_RUNS, MAX_STEPS = 30, 3000
res = {True: [], False: []}
for flag in (True, False):
    for seed in range(N_RUNS):
        m = run_headless(Config(signaling=flag, seed=seed), MAX_STEPS)
        res[flag].append(dict(t=m.t, done=m.done(), hist=m.history,
                              stranded=sum(r.state == Robot.STRANDED for r in m.robots)))

for flag in (True, False):
    name = "ON" if flag else "OFF"
    bad = [s for s in range(N_RUNS) if not res[flag][s]["done"]]
    st = [s for s in range(N_RUNS) if res[flag][s]["stranded"] > 0]
    print(f"{name}: unfinished seeds {bad}, seeds with stranded robots {st}")

ok = [s for s in range(N_RUNS) if res[True][s]["done"] and res[False][s]["done"]]
print(f"seed 0 finish: ON {res[True][0]['t']}, OFF {res[False][0]['t']}  (expect 757 and 1094)")
print(f"runs used (finished in both scenarios): n = {len(ok)}")

stats_out = {}
for flag in (True, False):
    x = np.array([res[flag][s]["t"] for s in ok])
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    stats_out[flag] = x
    print(f"signalling {'ON' if flag else 'OFF'}: mean={x.mean():.1f}, sd={x.std(ddof=1):.1f}, "
          f"95% CI=({x.mean()-half:.1f}, {x.mean()+half:.1f}), min={x.min()}, max={x.max()}")

on, off = stats_out[True], stats_out[False]
t, p = stats.ttest_rel(on, off)
print(f"paired t = {t:.2f}, p = {p:.4g}")
print(f"reduction in mean cleanup time = {100*(1-on.mean()/off.mean()):.1f}%")

np.savetxt("abm_finish_times.csv", np.column_stack([ok, on, off]), delimiter=",",
           header="seed,signalling_on,signalling_off", fmt="%d")

plt.figure(figsize=(8, 5))
for flag, lab in ((True, "Signalling ON"), (False, "Signalling OFF")):
    curves = [res[flag][s]["hist"] + [res[flag][s]["hist"][-1]] * (MAX_STEPS - len(res[flag][s]["hist"]))
              for s in ok]
    plt.plot(np.mean(curves, axis=0), label=lab)
plt.xlabel("Time step"); plt.ylabel("Litter remaining (mean of runs)")
plt.title(f"Effect of swarm signalling ({len(ok)} runs each)")
plt.legend(); plt.grid(alpha=0.3)
plt.savefig("signaling_comparison_final.png", dpi=200)
print("saved signaling_comparison_final.png and abm_finish_times.csv")