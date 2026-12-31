# Profiles

A profile holds the settings of one search: `profiles/WORLD/REGION/BIOME.prof`. One directive a line, `#` starts a
comment. The parser is `core/profile.hpp`; an engine copies the text into its `run.json`, together with what the command
line changed, so every run records what it searched with.

What the stages do and why they are there is in [DESIGN.md](DESIGN.md); how the numbers are found, in
[TUNING.md](TUNING.md). This page is the reference.

**The comments at the head of the profiles.** "Test run, floods lowered to count more finds: 75 patches of 86M+ in 664 s"
is what the profile found on one GTX 1080 Ti or 1080 with its flood thresholds and candidate size lowered. As it stands it
reads more seeds a second and logs only what is near the record.

**Units.** Places and distances are in quarts (cells of 4 blocks), sizes in millions of blocks². CHANNEL is `temperature`,
`humidity`, `continentalness`, `erosion`, `weirdness` or `shift`. OCTAVE is the octave's number as the game counts it: -10 has a
wavelength of 2^10 quarts. A *phase* is where between two lattice planes of an octave the plane y = 0 lies, 0 to 1: at 0.5 the
octave swings most, at 0 least. Each noise is the sum of two *stacks*, A and B, of the same octaves; an octave's
condition holds for both.

## Every profile

| directive | meaning |
|---|---|
| `target BIOME` | the biome's key in `core/biome_names.hpp` |
| `world sb\|lb` | default world type or large biomes |
| `region origin\|bounded\|unbounded` | the patch at block (0, 0) (`bin/origin`); anywhere inside the border; anywhere (`bin/anywhere`) |
| `y Y` | the height measured at: 256 for surface biomes, the record list's height for cave biomes |
| `seeds ap\|splitmix\|direct` | how index k becomes a seed (`core/gate.hpp`). With `ap` the gate mixes once a seed, not three times |
| `gate CHANNEL OCTAVE CENTRE HALF` | the phase gate: both phases of the octave within HALF of CENTRE |
| `phasesum LIMIT CHANNEL OCTAVE WEIGHT ...` | the sum of WEIGHT x \|phase - 0.5\| over these octaves and both stacks is at most LIMIT (WEIGHT under 0: the phase should be near 0). Taken with the gate; the windows it implies are added to it |
| `flood STEP [conn8] [options] NEXT` | a flood on a lattice of STEP quarts from the place; the next line runs if its estimate reaches NEXT. After the last one comes the exact count |
| `candidate V` | exact sizes from V are reported (`candidates.txt`) |
| `window Q` | half the side of the square that lattice floods may fill, in quarts |

Options of a `flood` line:

| option | |
|---|---|
| `conn8` | eight neighbours instead of four. A coarse lattice needs them: with four it cuts a patch at its narrow necks |
| `lowpass=OCT` | only the octaves up to OCT and no shift: a cheap first estimate that follows a region through its necks |
| `near=W` | with `lowpass`, at (0, 0): every target cell within W steps of the origin (at most 2) starts the flood |
| `w=F` | the weirdness times F first: near a river counts as river, so that a coarse lattice sees one |
| `contour[=MASK]` | for a target that is a thin band of weirdness around 0 (rivers): the flood follows the line where the weirdness changes its sign; `=MASK`: by tiles, the other channels on a lattice of MASK quarts (`core/gpu/contour.cuh`) |
| `starts=K` | whole world: up to K places of one patch go on to the next flood |
| `mean` | whole world: NEXT is for the mean of this estimate and those of the lines right before that say `mean` too. A patch held together by narrow necks falls apart on one lattice and not on the next |

## (0, 0)

Between the gate and the floods a (0, 0) profile has one of two designs, a running cost or (a few profiles) plain cuts.

**The running cost.** How far a world is from what large patches have, in nats, added up stage by stage. After each stage the
seed goes on only while the sum is at most that line's LIMIT.

| directive | meaning |
|---|---|
| `phasecost LIMIT CHANNEL OCTAVE CENTRE WEIGHT ...` | the start of the sum, from the phases alone: WEIGHT x s(2d) over the octaves (at most 16) and both stacks, d the phase's distance from CENTRE, s(t) = t²(3 - 2t) |
| `gatecost LIMIT CHANNEL OCTAVE CENTRE WEIGHT ...` | the same sum taken inside the gate and then forgotten: the sum of the `disc` lines starts at 0. Centres 0 and 0.5, at most 12 octaves |
| `gatesteps HALF LIMIT1 LIMIT2` | the `phasecost` line as the gate itself, in steps: the first stack's phase of its first octave within HALF; the cost of that octave at most LIMIT1; with the second octave at most LIMIT2; then all. A box of windows loses a seed with one phase just outside; the steps ask for the sum. On CUDA cards, with `seeds ap`; elsewhere the `gate` lines serve, which must then hold all that the steps let through |
| `disc CHANNEL OCT[,OCT..] CENTRE WIDTH R:N[,R:N..] [abs] <= LIMIT [z=Z] [var=W]` | adds (v - CENTRE)² / (2 WIDTH²), v the mean of the octaves' sum over N points on each circle of R quarts around (0, 0) (`0:1`: the origin itself). `R:g` in place of the circles: a mean weighed by a Gaussian of R quarts, exact, for patches that span several cells of an octave. `abs`: \|v\|. `z=Z`: the first stack is tested alone, with Z standard deviations of room for the second. `var=W`: the points' spread counts too. At most 8 lines and 32 points |
| `areagrid STEP REACH [diag] <= LIMIT` | the soft area, in place of the discs: how much of the climate around the origin suits the target. The points STEP quarts apart out to REACH (`diag`: every other one). S = -log of the mean over the points of exp(-sum over the channels of (v - CENTRE)² / (2 WIDTH²)). An octave that is not made yet is integrated out: its variance, known from its phase, is added to WIDTH². LIMIT: for S from the phases alone, with the `phasecost` terms |
| `areablur Q` | the octaves as Gaussian means over Q quarts around the points, not values there: 1, 3 x 3 or 5 x 5 points (`areagrid STEP 0`, REACH 1.42 STEP, 2.83 STEP). S counts from its value at v = 0 |
| `areachannel CHANNEL CENTRE WIDTH [abs]` | a channel of the soft area |
| `area CHANNEL OCTAVE <= L1 L2` | the next stage: the octave of the stack with more variance is made at every point, S at most L1; then the other stack's, S at most L2. At most 10 lines |

**Cuts.**

| directive | meaning |
|---|---|
| `cut CHANNEL OCT[,OCT..] <=\|>= V [skip=Z]` | the octaves' part of the noise at (0, 0, 0) against V. `skip=Z`: the second stack is not made when even Z of its standard deviations could not bring the sum there |
| `cut CHANNEL OCT <=\|>= V ring=R:W[,R:W] first=F` | one octave: its value at the origin plus W times its mean over 8 points R quarts away, against V for both stacks and against F for the first alone |
| `cascade on` | on the card: cuts on the same octaves share one sum, and what needs no shift comes before the origin test. The same seeds pass |

**Before the floods.**

| directive | meaning |
|---|---|
| `count STEP K OCT N:M[,N:M..] [w=F]` | points of a (2K + 1)² lattice of STEP quarts around the origin, in an order that spreads them, by the octaves up to OCT and without the shift: of the first N at least M must be the target. At most 10 such pairs, K at most 16. `w=F` as in `flood` |

Every seed that is left must then have the target at the origin itself: first by the climate there, and last by the block
(0, y, 0) through the game's block-level zoom, where MC-Measure starts.

A **front** (`profiles/sb/fronts/*/front.prof`) is a profile that ends after its cuts or discs, without floods: `bin/origin
FRONT:A:B` lets it choose the seeds for A and B, which have no `gate`.

## The whole world

**Which worlds.** Large patches crowd into few worlds; these lines pick them. Except for `gate`, `phasesum` and a plain `worth`
they need a CUDA card. They take shares, not values: the engine finds the levels when it starts, from seeds that
really passed the stage before, and prints them.

| directive | meaning |
|---|---|
| `seq KEEP [KEEP2] [options]` | from the octaves' permutations alone (`core/seqstat.hpp`), without any noise: how much the blurred octaves of a world vary, weighed by the lines below. The share KEEP of the gated worlds goes on. KEEP2: then the widest octaves' worth exactly, one by one, and the share KEEP2 of those goes on. Options: `every=2` (every second row and column), `exact=N` (at most N octaves), `quick`, `way=F` (`core/gpu/seqscreen.hpp`) |
| `worth TILT VALUE [options]` | a world's *worth*, ln mean exp(TILT x score) over stack A's plane plus the same over stack B's, from tables, must reach VALUE. It counts how much high ground a world has. Options: `sub=K` (tables K times coarser), `keep=SHARE` (with `seq`: a share in place of VALUE), `first=V:SUB[:TERMS]` (before it, the same from the first TERMS terms on coarser tables; `~SHARE` for V), `peaks=BAR1:BAR2` (from the cells that carry it, without tables). With VALUE -1e30 and no `keep` no table is made and the terms only serve `seq` and `joint` |
| `worthterm CHANNEL OCTAVE TILT blur=Q [either]` | the worth's own terms in place of the scan's `coarse` ones. `worth 1 ..` takes the tilts as they are. `either`: large patches have this channel with both signs |
| `trait CHANNEL OCTAVE ALPHA blur=Q` | ALPHA x half the variance of that octave under a blur of Q quarts, added to the worth and to the sum of `seq`: over 0 for a channel that has to swing, under 0 for one that has to stay in a band |
| `seqtrait CHANNEL OCTAVE ALPHA blur=Q` | the same for the sum of `seq` alone, which then has no other terms |
| `joint KEEP [lead=h-8] [side=1\|2\|4] [bar=SDS] [every=2]` | of what `seq` leaves, the share KEEP with the best joint worth: ln mean exp of the sum of all worth terms, from the few cells that carry it (`core/gpu/jointworth.cuh`). It replaces the tables. `lead`: the octave whose peaks are looked at |
| `joint2 KEEP`, `jointterm CHANNEL OCTAVE TILT blur=Q`, `jointtrait CHANNEL OCTAVE ALPHA blur=Q` | a second joint worth with more terms, for what the first leaves |
| `jointcost KEEP BAR1 BAR2 [TRAIT [VIEWS]]` | the same place in the order, by a cost: how near the stacks' extremes come to the first VIEWS views, plus TRAIT x the sum of `seq`. For biomes that want a climate in a band, not past a bound |
| `phasecost ...` | as at (0, 0), taken in the gate: a joint limit for octaves that no window is worth (centres 0 and 0.5) |

**Where in a world.** A stack repeats after some period P, so its climate is a table of one period. The scan looks for the cells
of table A that meet a good cell of table B somewhere in the world.

| directive | meaning |
|---|---|
| `coarse CHANNEL OCTAVE COEF [blur=Q]` | a term of the scan's score. `blur`: its Gaussian mean over Q quarts; the best is about the radius of the wanted patch |
| `table R RB [exact] [blur=S] [screens=R:RB]` | the cells of tables A and B in quarts. `exact`: the blurs in closed form, not of the table's own samples, which alias. `screens`: the cells in which `worth` counts its steps, if not these |
| `scan FA PLACES BUCKET [stride=K]` | the best share FA of A's cells at each of their copies in the world; the best PLACES of a world, one in each BUCKET x BUCKET square |
| `fine CHANNEL OCTAVE COEF` | a term of the exact score at those places |
| `sites STEP HALF COUNT` | the fine score on a grid around each place; COUNT go on (on the card: the first to arrive, so leave room for all, 80000) |
| `view CENTRE WIDTH [abs\|slope\|curve\|energy]`, then `viewterm CHANNEL OCTAVE COEF [blur=Q]` lines | in place of the score: the scan seeks the places of least cost, the sum over the views of ((v - CENTRE) / WIDTH)² / 2, v the sum of the terms. `slope`: v's slope along x and along z in 1000 quarts; `curve`: half its second slope (`fd` and `move`: see the head of `core/profile.hpp`); `energy`: how rough the terms are. At most ten, a slope or a curve counts for two |
| `lean CUT1:CUT2[:SLACK[:CELLS[:SLOPES[:MEET]]]]` | the views' scan by one bound on the cost for all worlds instead of a list for each (`core/gpu/leanscan.cuh`). Pairs of cells whose cost by the leading views is at most CUT1 are looked at with all views; places of cost CUT2 or less go on. The leading views are those that repeat within CELLS cells; SLOPES 1: slopes lead too; MEET: how near, in cells, the two cells of a pair must come |
| `stacks 2` | views without `lean`: the best cells of both stacks lead the scan, FA the share of each |
| `viewbox TAU BELOW` | views without `lean`: a cheap test of a pair before its cost: no view alone over TAU |
| `points SIGMA`, `pview s\|v\|q CENTRE WIDTH OFF WEIGHTS..` | views made from points half a cell apart (`core/gpu/points.cuh`) |
| `rescan PAIRS WEIGHT RADIUS [MID]`, `rescanband CHANNEL FIRST LAST LO HI WIDTH` | the best pairs scored again by how many points around them lie in the bands of up to three channels, for narrow ragged biomes (`core/gpu/rescan.cuh`) |
| `radius Q` | the region searched (default 7,499,996, the world border). Under `region unbounded`, with 331 or more copies of a table along an axis, the scan goes by residue classes and its cost no longer grows with the radius |

**Which places.** The target's own rule, at a few points, for every site. On the card.

| directive | meaning |
|---|---|
| `share STEP HALF MIN TOP [LOOK]` | a look: the target's rule at a (2 HALF + 1)² lattice of STEP quarts around each site. The best TOP sites of a world whose share of target cells reaches MIN go to the floods, each from a cell well inside its largest group of target cells. LOOK: with more sites than this, a cheaper first look at all of them picks LOOK |
| `soft CUT STEP N [MIN [KEEP [CUT1 N1]]]` | that first look by the *soft area*: the mean over a disc of N points across its radius, STEP quarts apart, of the chance that the point is the target given only the octaves up to 2^-CUT. No site under MIN. KEEP: a cheaper pass first (CUT1, N1), whose best KEEP get the whole one. The floods come in its order |
| `soft3 CUT STEP N MIN` | a third, finer pass at the LOOK places; it then gives the floods' order, and none under MIN gets a flood |
| `softlast CUT STEP N M` | the soft area once more around the cell the flood starts from, for the order |
| `order K [LEAST]` | the order of the looks and the floods is by the count of target cells + K x the scan's score; no flood under LEAST |
| `probe STEP RINGS` | without a card: the flood starts at the first target cell on RINGS rings of STEP quarts around the site |
| `take N` | so many worlds are scanned, looked at and flooded together (16; at most 256) |
| `hold STEP [SECONDS [MANY]]` | floods with a step under STEP wait until MANY of them are there or SECONDS have gone by: a pass on the card takes as long as its longest flood |

## Supported, but in no profile here

Each of these was better in some earlier design and has been overtaken, or helps in a case of its own.

| directive | meaning |
|---|---|
| `zoom off` | (0, 0): do not ask that the block at the origin is the target |
| `origin CHANNEL <=\|>= V` | (0, 0): the exact value at the origin |
| `look CHANNEL R mean\|min\|max <=\|>= V` | (0, 0): the channel's coarsest octaves at 8 points on a circle of R quarts, their mean, least or largest value against V. At most 6 |
| `ring R K M` | (0, 0): the target at M of K points on a circle of R quarts |
| `phasesum2 LIMIT ...` | `phasesum` with squares |
| `amp V [terms=N] [sub=K] [margin=M]` | whole world: the largest value of table A plus the largest of table B reaches V |
| `band CHANNEL CENTRE HALF`, `bandslope R` | the scan for a target in a narrow band: places nearest CENTRE and flattest |
| `ideal CHANNEL CENTRE WIDTH [abs]` | the scan for the nearest climate, a `view` without a blur |
| `floor PLACE [WORLD]` | no look at sites of a score under PLACE, nor at worlds whose best one is under WORLD |
| `density R N MIN [R2]` | at least MIN of N samples within R quarts are the target |
| `zone CHANNEL >=\|<= V STEP MIN [pre=S:F] [window=Q] [starts=K]` | floods start inside large zones where the channel is past V |
| `peek STEP HALF LEAST` | a cheap look at every site before the full one |
| `spread STEP MUL LEAST TOP MIN [w=F]` | a coarse flood at every site in place of the looks |
| `sift K LEAST A BAR` | a second condition on count and score, before and after the first flood |
| `softcount K` | with `soft`: the look's count takes part in the order |

## Changing a profile from the command line

`key=value` after the engine's own arguments. Most directives of one number have a key of the same name (`candidate=`,
`window=`, `radius=`, `order=`, `take=`, `stacks=`, `zoom=`, `cascade=`, `seeds=`, `amp=`, `phasecost=`, `gatecost=`, `joint2=`,
`bandslope=`, `softcount=`, `ordermin=`). Those of several take them with colons, as `soft=CUT:STEP:N:MIN`,
`share=STEP:HALF:MIN:TOP`, `lean=CUT1:CUT2`, `seq=KEEP:KEEP2`, `worth=TILT:VALUE`, `hold=STEP:SECONDS`, `gatesteps=HALF:LIMIT1:LIMIT2`,
`soft3=`, `softlast=`, `viewbox=`, `rescan=`, `jointcost=`, `floor=`, `sift=`, `spread=`, `peek=`, `ring=R:K:M`. 0 mostly turns a
stage off. The rest:

| key | |
|---|---|
| `floodscale=F`, `flood.N=V` | every flood threshold times F; the N-th one (from 0) |
| `ladder=STEP[c][wF][lK][nK][sK][r]:NEXT/...` | these floods in place of the profile's: `c` conn8, `wF` w=F, `lK` lowpass=-K, `nK` near=K, `sK` starts=K, `r` contour |
| `gate.N=HALF`, `gatehalf=h-8:0.1,c-9:0.2`, `gatewide=F`, `gates=0` | the N-th window; windows by their octave; all F times as wide; none |
| `cut.N=V`, `cutfirst.N=V`, `disc.N=LIMIT`, `area.N=LIMIT`, `look.N=V`, `looks=0` | the N-th line's bound (`area`: 2 x line + stack) |
| `joint=KEEP[,lead=h-8][,side=2][,bar=2]`, `seqevery=2`, `seqexact=N` | |
| `worthkeep=SHARE`, `worthsub=K`, `worthfirst=V:SUB[:TERMS]`, `worthterms=0`, `worthseq=1`, `peaks=BAR1:BAR2`, `tilt=T`, `tiltx=F`, `traits=F` | the parts of `worth`; `tiltx` multiplies the tilt, `traits` every trait's weight |
| `fa=`, `places=`, `bucket=`, `stride=`, `table=R:RB`, `exact=0\|1`, `blurall=Q` | the parts of `scan` and `table`; one blur for all `coarse` terms |
| `sites=COUNT`, `sitegrid=STEP:HALF`, `top=`, `sharemin=`, `look=` | the parts of `sites` and `share` |
| `widths=F`, `views=0`, `pairmove=0`, `rescanband.N=LO:HI:WIDTH` | all view widths times F; no views |
| `ampsub=K`, `ampmargin=M` | |

## A new profile

1. Look at a neighbour first: a biome with a similar climate and size is a better start than an empty file.
2. For a target without one (another world type, say): run `bin/survey`, then `python3 -m octavian calibrate RUN --write` makes
   a first draft for `bin/origin`, and with `--region bounded` for `bin/anywhere`.
3. Set the floods from the size you want (`candidate` a little under it), and fit the rest: [TUNING.md](TUNING.md).
4. Run it against what you had, on fresh seeds: `python3 -m octavian compare` ([EVALUATION.md](EVALUATION.md)).
