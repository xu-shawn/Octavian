#!/usr/bin/env python3
"""The engines end to end: short runs from seed index 0 with low thresholds, so that they find something in seconds, and every
candidate they report measured again by bin/mcmeasure: the biome and the size must be the same. On an NVIDIA card (`make cuda`) the
runs are longer, as the card's choice of seeds and worlds is far stricter.
usage: tools/check_engines.py [THREADS]      exit 1 on any difference, and when a run finds nothing"""
import os, re, shutil, subprocess, sys, time

root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); os.chdir(root)
threads = sys.argv[1] if len(sys.argv) > 1 else str(os.cpu_count() or 4)
RUNS = [   # what, engine, arguments before the run directory, options, how many times as many seeds on a card
    ('(0, 0), a surface biome', 'origin', ['profiles/sb/origin/snowy_slopes.prof', '0', '200000000'], ['floodscale=0.25', 'candidate=1.3'], 50),
    ('(0, 0), a cave biome', 'origin', ['profiles/sb/origin/lush_caves.prof', '0', '20000000'], ['floodscale=0.25', 'candidate=5'], 50),
    ('(0, 0), two biomes in one run', 'origin', ['profiles/sb/origin/taiga.prof,profiles/sb/origin/beach.prof', '0', '20000000'], ['floodscale=0.1', 'candidate=0.25'], 50),
    ('inside the border', 'anywhere', ['profiles/sb/bounded/snowy_slopes.prof', '0', '60000'], ['floodscale=0.5', 'candidate=3'], 50000),
    ('past the border', 'anywhere', ['profiles/sb/unbounded/snowy_slopes.prof', '0', '3000000'], ['floodscale=0.6', 'candidate=3'], 1),
    ('every biome at (0, 0)', 'survey', ['sb', '0', '1500'], ['cand=0.2', 'exact=0.2', 'refine64=0.1', 'refine32=0.1', 'refine16=0.1', 'refine8=0.1', 'base=1000'], 1),
    ('the same with large biomes', 'survey', ['lb', '0', '60'], ['cand=0.2', 'exact=0.2', 'refine64=0.1', 'refine32=0.1', 'refine16=0.1', 'refine8=0.1', 'base=1000'], 1),
]
names = dict(re.findall(r'\{\d+, "(\w+)", "([^"]+)"\}', open('core/biome_names.hpp').read()))
bad = 0; out = 'build/check_engines'; os.makedirs('build', exist_ok=True)
card = 'CPU only' not in subprocess.run(['bin/anywhere', RUNS[3][2][0], '0', '10', out, '1'], capture_output=True, text=True).stderr
for what, engine, head, options, more in RUNS:
    shutil.rmtree(out, ignore_errors=True); t = time.time(); head = head[:2] + [str(int(head[2]) * (more if card else 1))]
    extra = [f'records/{head[0]}_origin.txt'] if engine == 'survey' else []
    run = subprocess.run([f'bin/{engine}'] + head + [out, threads] + extra + options, capture_output=True, text=True); t = time.time() - t
    lines = [l.split() for l in open(f'{out}/candidates.txt')] if run.returncode == 0 else []
    if not lines:
        bad += 1; print(f'{what}: FAILED, no candidates (exit code {run.returncode})\n{run.stderr[-600:]}'); continue
    wrong = 0; largest = max(int(l[6]) for l in lines)
    for seed, x, z, world, y, biome, blocks in (l[:7] for l in lines[:200]):
        args = [seed, x, z] + (['LB'] if world == 'LB' else []) + ([y] if y != '256' else [])
        answer = subprocess.run(['bin/mcmeasure'] + args, capture_output=True, text=True).stdout.strip()
        m = re.search(r'Biome: ([^|]*?)(?: LB)? \|.*Blocks\^2 Size: (\d+)', answer)
        if not m or m.group(1) != names[biome] or m.group(2) != blocks:
            wrong += 1; print(f'  DIFFERENT: {" ".join(args)}: {biome} {blocks}, mcmeasure: {answer}')
    bad += wrong; print(f'{what}: {len(lines)} candidates in {t:.1f} s, the largest {largest:,}; of {min(200, len(lines))} measured again {wrong} differ', flush=True)
shutil.rmtree(out, ignore_errors=True)
sys.exit(1 if bad else 0)
