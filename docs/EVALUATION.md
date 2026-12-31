# Evaluating a searcher

The question is always: **how long until this search, on this hardware, finds a patch of at least X?** X is
usually the size to beat. Everything below is a piece of that answer, and `python3 -m octavian` computes each piece
from the run files.

## Run files

An engine run writes a directory:

| file | contents |
|---|---|
| `run.json` | engine, version, profile text, arguments, threads, devices, cost per hour, seed numbering, first index |
| `progress.jsonl` | one line per minute: elapsed seconds, seeds done, next index, per-stage counts (in, out) and time shares |
| `hits.csv` | one row per patch that reached a flood: `seed,x,z,biome,s32,s16,s8,s4,exact` (blocks², 0 = flood not run) |
| `worlds.csv` | `bin/anywhere`: one row per scanned world (none with `worldlog=0`) |
| `candidates.txt` | exact counts from the candidate size on: `seed x z SB\|LB y biome blocks²` |
| `verified.txt` | written by `tools/run.sh`: MC-Measure's answer for each candidate |

`size` is the exact count where there is one, else the finest lattice estimate. `hitfloor=F` leaves out patches under F
times the candidate size: use it for searches, and leave it out where small patches are to be counted.

## Definitions

Run: duration T (hours, wall clock), cost c ($/h, optional), threads n_t, seeds N, patch sizes s_i.

- **Rate** r(y) = #{s_i ≥ y} / T, per hour. Per thread-hour divides by n_t, per dollar by c. The 95% interval is
  the exact Poisson (Garwood) interval of the count, divided by T.
- **Completeness.** Only patches that went through the whole cascade have exact sizes. Below the level from which
  every patch is measured exactly, the counts depend on lattice estimates and on the cascade thresholds. Reports name
  the level `y_c` above which the counts are exact. A recall test measures how many patches the cascade loses near
  it.
- **Tail.** Above y0 ≥ y_c the excesses e_i = s_i − y0 are close to exponential. The e-fold L is their mean (the
  maximum-likelihood estimate), with the exact interval from 2nL̂/L ~ χ²(2n). A generalised Pareto fit gives the shape
  ξ: if ξ < 0 is significant, the tail softens at the top and the exponential forecast is optimistic. Reports show both.
- **Time to X** T_X = 1 / (r(y0) · exp(−(X − y0) / L)). Its spread on the log scale is
  var(log T_X) ≈ 1/n + ((X − y0) / L)² / n. The interval is exp(±1.96·√var), from the n patches above y0.
- **Raising vs flattening.** For two searchers A and B,
  log(T_X^B / T_X^A) = log(r_A(y0) / r_B(y0)) + (X − y0)(1/L_B − 1/L_A).
  The first term is a uniform gain (more patches of every size). The second grows with X (a flatter tail). Tail
  shaping is work on the second term.
- **Arms.** A comparison of settings runs each arm on the same machine for the same time. Seed ranges differ unless
  the comparison is about equivalence. Reports give the rate ratio with its exact interval (the conditional binomial
  of the two counts), the e-fold difference, and the time-to-X ratio.
- **Equivalence.** An optimisation that should not change results is checked on one seed range: the sorted
  `hits.csv` rows of the two runs over the indices both covered must be identical.
- **Recall.** A list of known large patches (seed, place, size) is run through a pipeline with every filter
  reporting instead of dropping. Recall by size bin says what a filter costs on the tail, which a short arm cannot
  show because the tail is rare.
- **Stage profile.** Per stage: seeds in and out (pass rate) and the share of time. The cost of a stage per seed
  that reaches the end is what an optimisation removes. (On a card the shares are those of kernels that overlap, and no
  measure of what a stage costs: `tools/fit/origin_prices.sh` measures that.)
- **Calibration.** The fits that set a first profile: the effect of each gate layer's phase (log rate against
  -cos 2 pi phase, per stack), cut thresholds against the share of the tail they keep.

## Commands

```
python3 -m octavian report RUN [RUN ...] [--y0 2.5e6] [--x 5.2e6,5.5e6] [--target sb/origin/snowy_slopes]
python3 -m octavian compare RUN_A RUN_B [--y 3e6]      # arms: rate ratio, e-fold difference, time-to-X ratio
python3 -m octavian equiv RUN_A RUN_B                  # identical rows over the common seed range
python3 -m octavian recall REFERENCE.csv RUN            # known patches found, by size bin
python3 -m octavian stages RUN                          # pass rates and time shares
python3 -m octavian records SHEET.xlsx                  # records/*.txt from a newer copy of the spreadsheet
python3 -m octavian calibrate SURVEY_RUN [--write]      # first profiles from a run of bin/survey (TUNING.md)
```

`--target` reads the size to beat from `records/`, and the report adds the time to it.

## Comparing two profiles

- **Side by side on one card**, in turns, a few minutes each, on seeds that had no part in making either. Two cards of the same
  name differ by more than most improvements.
- **Count from a common absolute size.** The gain is the ratio of the finds a second at or over it. Take it above the last
  flood threshold of both profiles: below, a threshold decides what is counted, and just above one the finds pile up.
- **As large as the counts allow**: 0.7 to 0.8 of X and more. A narrower choice of seeds nearly always helps small patches less
  than large ones or the other way round, so a ratio at 0.5 X says little about X. Do not draw a line through the ratio at small sizes and
  extend it to X: most of its slope is noise.
- **Counts are small.** 40 finds against 60 has an interval of 1.0 to 2.3. One pair of runs tells a factor of 2, not 1.2; for less, take several
  biomes with the same change together, or longer runs.
- **The run that picks a winner cannot measure it.** The best of several arms is partly luck. Give the number from a second run on
  fresh seeds.
- **An estimate is not a size.** In a short run few patches reach the exact count; the others are counted by the estimate of
  the lattice that stopped them. That is fair only where both profiles have the same flood lines above the size counted at.
- `tools/fit/origin_arms.sh` runs (0, 0) profiles in turn; `tools/fit/ab_tail.py` counts the finds of whole-world runs at common sizes.

