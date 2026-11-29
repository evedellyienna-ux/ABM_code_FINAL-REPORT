import numpy as np
from litter_swarm import Config, LitterModel, Robot

def check_run(cfg, max_steps=3000):
    m = LitterModel(cfg)
    n_total = len(m.litter)
    while not m.done() and m.t < max_steps:
        m.step()
        carried = sum(r.carrying for r in m.robots)
        assert m.remaining() + m.delivered + carried == n_total, "litter not conserved"
        for r in m.robots:
            assert r.battery >= 0, "negative battery"
            assert 0 <= r.pos[0] <= cfg.width and 0 <= r.pos[1] <= cfg.height, "left map"
            for ob in m.obstacles:
                assert np.linalg.norm(r.pos - ob.pos) >= ob.radius, "inside obstacle"
    stranded = sum(r.state == Robot.STRANDED for r in m.robots)
    return m.t, m.history, stranded, m.done()

print("--- Checks 1-3: conservation, battery, position (30 seeds x ON/OFF) ---")
flagged = []
for flag in (True, False):
    for seed in range(30):
        t, h, s, fin = check_run(Config(signaling=flag, seed=seed))
        if s > 0 or not fin:
            flagged.append((("ON" if flag else "OFF"), seed, t, s, fin))
print("all 60 runs passed the assertions")
print("runs with a stranded robot or not finished:", flagged)

print("--- Check 4: same seed gives identical results ---")
for flag in (True, False):
    for seed in (0, 1, 2):
        a = check_run(Config(signaling=flag, seed=seed))[:2]
        b = check_run(Config(signaling=flag, seed=seed))[:2]
        assert a == b
print("identical for seeds 0, 1, 2 (ON and OFF)")

print("--- Check 5: worse sensors should slow cleanup (10 seeds, signalling ON) ---")
for p in (0.85, 0.4):
    ts = [check_run(Config(detect_prob=p, seed=s))[0] for s in range(10)]
    print(f"detect_prob={p}: mean steps = {np.mean(ts):.0f}")