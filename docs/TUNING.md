# Making a profile better

What tuning these profiles taught, and which tool does what. The numbers are from GTX 1080 and
1080 Ti cards with a few slow CPU threads beside them. X is the size you want, "the record" the size to beat, R the radius of a disc of area X, in
quarts. "x1.5" means 1.5 times as many finds a second of the size in question, on fresh seeds.

Build the tools with `make fit` (no card needed) and `make cuda`. Each says at its head what it reads and writes. The shell
scripts in `tools/fit/` run from the repository's folder, keep their scratch files in `smp/` and mostly need a card.

## Rules that hold for both searches

1. **Judge by finds of a very large size a second**, not by seeds a second, not by the share of patches kept, and not by finds of half
   the size. [EVALUATION.md](EVALUATION.md), "Comparing two profiles", has the rest.
2. **Fit to patches that nothing had chosen.** Patches from an ordinary search carry its windows: a fit takes those for a property
   of large patches and makes the next profile narrower still. One such fit held 66% of the known patches and on real seeds found 1 patch where a fit to an even sample found 10.
   Open the profile up first (`loosen_origin.py`, `loosen_anywhere.py`), or use synthetic worlds (below).
3. **Then hold back a part.** A fit always looks better on its own patches. Few patches (under 100) promise far too much.
4. **Money is spent evenly.** If one stage takes most of the time, loosen it: the stages after it can take more. If the last
   ones do, tighten what comes before.
5. **Look for windows that throw away good seeds.** Phases are uniform over the seeds, so the density of the finds near a window's edge, over their mean
   density in it, tells what the seeds just outside are worth. Near 1: widen the window, or drop it, and make the stage after it
   stricter (x1.5 to 1.7 in three biomes). A window can even stand on the wrong side: large oceans want a *quiet* temperature, since they span several of its cells, and had been searched among the loud ones.

## The whole world

**The scan's terms.** `bin/patchfit` lists what each octave looks like in known patches and at random places of the same worlds,
under blurs of several widths; `blurfit.py` picks octaves, weights and widths. The best width is 0.7 to 1.6 radii of the patch. Without a blur the
scan finds the best *point* for a biome, not the largest patch: the step to blurred terms was worth x2 to x17. Use `table ... exact`, with cells no wider
than the narrowest blur.

**Views** (`view`, `viewterm`) ask for a climate near a centre rather than for much of something, and beat the linear score in
most biomes.

1. `bin/patchfeat` takes values and slopes of every wide octave at the *centroid* of each known patch, not at some cell of it,
   and at random places; `patchviews.py PROFILE FEATURES` writes the profile with the views that tell most. `viewfit.py` does the same
   from synthetic worlds.
2. New views need a new cut: a `lean` cut is in nats from the views' own ideal climate, and that zero moves with them.
   `leancut.sh PROFILE PLACES` finds the cut at which PLACES places a world pass.
3. Then the shares of the choice again: a cheaper scan wants a looser choice of worlds.

It pays where the scan loses much. To see what it loses, run it on the worlds of known patches, `seedlist=FILE` (`scansweep.sh` does it
for a list of settings). Where a scan already saw most patches of its worlds, new views gave x1.06; where it saw a fifth to a half, x1.5 to x2.7.

**A cut is right for one size.** A patch's cost by the views falls with its size, by 2 to 14 nats an e-fold. A cut made for X keeps fewer patches of
0.7 X, so a test at 0.7 X understates it.

**Which worlds.** The finds in a world go as exp(b W) with its worth W, b between 0.5 and 1.1 and growing with the size.

- The tilt of a term is CENTRE / (WIDTH² + the variance of the channel over the world), CENTRE and WIDTH from the climate inside large patches.
  Channels are summed at the same place *before* the exponential: a score that treats them as independent is much worse.
- In biomes with large patches the peaks matter (`worthterm`, `joint`); in small ones the variances alone (`trait`) do as well and are cheaper.
- `bin/worthfit` refits the terms by the finds of a loosely chosen run (`worthdata.py` prepares it).
- `bin/seqplan`, `bin/jointplan` and `bin/gateplan` try windows and shares on the card and print the combination that gives the most
  finds. The optimum is flat: a share ten times off costs 12 to 15%. For very large patches go stricter than the common ones suggest. `seqplan` plans too strictly on its own; give it `LAW=a`, a = 0.1 to 0.45 (the finds a world go as share^-a).
- When the choice is strict, the worlds it accepts have phases in a much narrower band than the gate allows. Narrow each window to the band
  that holds 99.3% of them, and raise the first share of `seq` by the same factor: the same worlds, for less work (x1.0 to x1.4).

**Looks.** Order the sites by the soft area (`soft`) in sprawling biomes (oceans, forest, plains), by count and score (`order K`, `orderfit.py`) in
compact ones. A look about 1.5 radii wide is better than a narrow one in large biomes. Leave room in `sites` for every site: the card keeps the first
that arrive, not the best.

**Floods.** `bin/steps` floods known patches on every lattice, `stepladder.py` makes the ladder: each threshold is the 5% quantile
of (that lattice's estimate / the exact size), times the last threshold.

- Eight neighbours at every coarse step (`conn8`). With four, step 32 saw 21% of the median large forest, with eight 69%.
- A ladder made from the patches of a strict one misses those with thin necks: take the patches from a loose run.
- Count *every* flood when you reckon what a ladder costs, not only those that are logged.
- Thin biomes (rivers): one coarse flood with the weirdness scaled down, or along the contour, then the exact count. The estimates of
  a river say little about its size.
- Cheap floods and counts wait for each other (`hold`, `take`), since a pass lasts as long as its longest flood.

**The log's warnings.** "lists were full" means that places were dropped because a fixed list had no room, and which ones depends on the
other worlds in the same pass. Tighten CUT1 or the shares.

## (0, 0)

**Worlds to fit to.** A profile for a very large X needs worlds that hold such a patch at the origin, and there are none to be had by
waiting. Three sources:

- *Synthetic worlds.* `bin/cardsample` (`bin/cardsample_cpu` without a card, slowly) makes worlds whose patch at the origin has any wanted size, with the right
  odds, and tells how rare they are (ln P). It works on the octaves, not on seeds, so no seed has them; the engines built with
  `make synth` search them (`bin/origin_synth ... synth=FILE`). In ragged biomes use `whole=F`, or the sampler prefers patches that are
  too smooth and the fitted phases come out too strict.
- *Real patches of the whole world.* A world with a large patch anywhere is, seen from a cell of that patch, a world with a large patch at the origin.
  `loosen_anywhere.py` makes a whole-world profile that hardly chooses its worlds; `bin/realworlds ... cells=K` moves its finds to the origin.
- *A loose run at (0, 0)*, for sizes well under X.

`origin_realfit.sh` goes the whole way for one biome: `OPEN=SECS` takes the second source, `LOOSE=SECS` the third. It fits gate, phase cost,
discs, `count` and floods to 70% of the patches and judges the result by the other 30%. `origin_sample.sh` does it from synthetic worlds.

**What the fits do.** `bin/originfeat` lists what a stage could see of a world; `origin_fit.py` puts gate, `phasecost` and `disc`
lines together, given the price of each; `area_fit.py` does it for `area` lines from `bin/gridfeat`; `count_fit.py` and `ladder_fit.py` find what stands before the full floods, from
`bin/countfeat`.

**Prices**, on a GTX 1080 Ti (`origin_prices.sh` measures yours):

| stage | |
|---|---|
| gate, first window of half width h | 24 + 40 (2h) + 35 (2h)² ps a seed |
| the sum of the phases | 0.15 ns a seed that the gate leaves |
| `disc`, an octave of a stack | 1.0 ns + 0.04 a point; a Gaussian mean 1.0 + 0.02 a lattice corner |
| everything behind the discs | 140 to 210 ns a seed with a `count` line, 400 to 670 without |

In most biomes the gate is 60 to 80% of the card. Windows and limits should be wide enough that the rest costs about as much.

**Judging.** `origin_judge.sh` runs profiles over a file of synthetic worlds (the share they find) and over real seeds (their speed); the product is what counts. `origin_check.sh` does it on
fresh worlds, `origin_confirm.sh` adds real finds at 0.4 to 0.8 X, `origin_arms.sh` compares profiles on real seeds alone, and shows what a stage does by overrides.

**Other lessons.**

- A first flood on the low octaves alone (`lowpass`) is cheap and pays where floods dominate. Give it `near=1`: often the origin is the target only
  because of the fine octaves, and the flood would have no start.
- Rivers: that first flood with the weirdness scaled down too (`w=.9 near=1 lowpass=-5`): x4.7.
- The octaves' offsets in x and z at the origin say nothing about the patch's size.

## A target without a profile

`bin/survey WORLD START COUNT RUN THREADS RECORDS` for some hours, then
`python3 -m octavian calibrate RUN --world lb --write` (and again with `--region bounded`): windows from a logistic fit on the phases, one cut at the
origin, floods from the survey's exact counts. That is a first draft, in plain `gate`, `cut`, `coarse` and `flood` lines, far
behind a tuned profile. From there: loosen it, collect patches, and go through the sections above.

## What did not help

So that you need not try it again, or know what to doubt:

- *Whole world.* Looser ladders where the scan is good. Floods at more places a world, once their order is good. A coarse flood at every site in place
  of the looks (`spread`): the better order in compact biomes, but dearer than the floods it saves. A cheap look before the look (`peek`). An amplitude screen
  (`amp`), except in desert and dripstone caves, where the worth has since replaced it. The lattice offset between the two stacks. Lines
  fitted to what a score misses among the worlds it had chosen itself: good on paper, level on new seeds.
- *(0, 0).* Looks at the climate on a circle (`look`), before the running cost took their place, helped in half of the biomes. The phase cost inside the gate (`gphase=1`) where the
  windows are narrow anyway.
- *Kernels.* A kernel that is 10% faster alone often gives nothing in the whole run, where another stage or the queue decides. Judge a change by whole runs.
