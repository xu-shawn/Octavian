#!/usr/bin/env python3
"""bin/measure (the core's patch count) against bin/mcmeasure (MC-Measure, the record sheet's tool) at random points:
small and large biomes, surface and cave heights. The two outputs must be the same line.
usage: tools/check_measure.py [N=60] [SEED=1]      exit 1 on any difference; patches MC-Measure needs over TIMEOUT s
(env, default 120) for are skipped and counted"""
import os, random, subprocess, sys, tempfile, time

here = os.path.dirname(os.path.abspath(__file__)); root = os.path.abspath(os.path.join(here, '..'))
n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
timeout = float(os.environ.get('TIMEOUT', 120))
heights = [None, None, None, '0', '-16', '-64', '12']
same = differ = skipped = 0; t_mine = t_ref = 0.0
for i in range(n):
    seed = rng.randrange(-2**63, 2**63)
    lb = rng.random() < 0.35
    r = rng.choice([2000, 100000, 29000000])
    x, z = rng.randrange(-r, r), rng.randrange(-r, r)
    y = rng.choice(heights)
    args = [str(seed), str(x), str(z)] + (['LB'] if lb else []) + ([y] if y else [])
    try:
        t0 = time.time(); ref = subprocess.run([os.path.join(root, 'bin', 'mcmeasure')] + args, capture_output=True, text=True, timeout=timeout, cwd=tempfile.gettempdir()).stdout.strip(); t_ref += time.time() - t0
    except subprocess.TimeoutExpired:
        skipped += 1; continue
    t0 = time.time(); mine = subprocess.run([os.path.join(root, 'bin', 'measure')] + args, capture_output=True, text=True).stdout.strip(); t_mine += time.time() - t0
    if mine == ref:
        same += 1
    else:
        differ += 1; print(f'DIFFERS {" ".join(args)}:\n  measure:   {mine}\n  mcmeasure: {ref}')
print(f'{same} patches the same, {differ} different, {skipped} skipped (MC-Measure over {timeout:.0f} s); '
      f'time: measure {t_mine:.1f} s, mcmeasure {t_ref:.1f} s')
sys.exit(1 if differ else 0)
