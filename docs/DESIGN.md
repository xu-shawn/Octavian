# How Octavian works

A search reads billions of seeds a second and finds a few patches a day that are worth looking at. This page
says what is measured, how a seed goes through the stages, and what runs on the card. [PROFILES.md](PROFILES.md) has the
settings of every stage, [TUNING.md](TUNING.md) how they are found.

## 1. Targets and sizes

A target is one cell of the record list:

| axis | values |
|---|---|
| biome | the list's 56 overworld biomes, and ice caves, new in Minecraft 26.4 |
| world | `sb` (default world type), `lb` (large biomes) |
| region | `origin` (the patch at block (0, 0)), `bounded` (anywhere inside the world border), `unbounded` (past it too) |
| height | y 256 for surface biomes; cave biomes at the list's height: dripstone caves 0, sulfur caves 0 (3 in the large biomes lists), lush caves and ice caves -16, deep dark -64 |

**The measure** is MC-Measure's, exactly:

- The biome of the block at (x, y, z), through the game's block-level zoom, picks the target.
- Then comes the 4-connected patch of cells (4 x 4 blocks, at height y / 4) from the nearest cell of that biome.
- For 15 land biomes (plains, desert, forest, dark forest, taiga, snowy taiga, snowy plains, savanna, badlands, wooded
  badlands, beach, snowy beach, stony shore, grove, snowy slopes) a river does not end the patch: a river or frozen river cell is
  crossed, but not counted, when the biome with its weirdness pushed out of the river band (by 0.0501 either way) is the target.
- The size is the number of cells x 16 blocks².

The climate is added up in floats over double coordinates and rounded as the game does it (Minecraft 26.3 and later); a biome
is looked up by 26.4's table. Sizes from tools that follow an older version differ: by a few cells in ten thousand for most
biomes, by much more for lush, dripstone and sulfur caves, whose climates 26.4 changed.

## 2. The idea

A biome is a box in the space of five climate values (temperature, humidity, continentalness, erosion, weirdness), and each
of them is a sum of octaves of Perlin noise. A patch is large where all five stay inside the box over a wide area. Two
things make that searchable:

- **The broad octaves decide.** Only octaves with a wavelength of the patch's size and more matter for whether a patch is
  huge; the finer ones roughen its edge.
- **On the plane y = 0 an octave's strength is known before it is made.** An octave's lattice planes are shifted up or down by a
  random offset. Where y = 0 lies halfway between two planes (phase 0.5) the octave swings most; where it lies on a
  plane (phase 0) it nearly vanishes. That offset is a few steps of the random number generator from the seed. A biome that
  needs an extreme climate wants its broad octaves loud, one that needs a middling climate wants them quiet.

So a search is a row of stages, each dearer than the one before and seeing fewer seeds:

| | (0, 0) | whole world |
|---|---|---|
| gate | the phases of the broad octaves | the same |
| world | | how much high ground the world has: from permutations, then from the octaves |
| climate | the octaves around the origin, one after another, against what large patches have there | a scan: where in the world do both noise stacks fit the target best? |
| look | the target's own rule at some points around the origin | the same, around each place |
| floods | on coarse lattices, then finer ones | the same |
| exact | the measure of section 1 | the same |

The gate is so much cheaper than anything after it that a search is mostly gate: 1.5 to 2.5 x 10^10 seeds a second on a GTX
1080 Ti at (0, 0).

### At (0, 0)

`engines/origin.cpp`. After the gate the profile adds up a *cost* in nats: how much rarer this seed's climate is among
large patches than it might be. The phases give the first part, then one octave after another is made at some points around the
origin (`disc` lines), or blurred over an area (`area` lines), and a seed is dropped as soon as its cost passes the line's limit. The
stack that says more comes first, and is tested before the other one is made. Then `count` asks the target's own rule at a
growing number of points, the origin itself is tested exactly, and the floods begin.

Several profiles can share one run. Without a card each has its own gate and stages. On a card a *family* shares one gate and
makes every phase once, and a *front* chooses the seeds for several similar biomes by what they have in common.

### In the whole world

`engines/anywhere.cpp`. An octave repeats after 256 of its cells, so all broad octaves of a stack repeat together after a
period P (262,144 quarts in the default world type). One table of a period holds the stack's climate everywhere. The second stack is the same
noise with x and z scaled by 337/331, so the two meet at another offset in every copy of the period.

*Which worlds.* Large patches crowd into few worlds: those where both stacks have much high ground. That is asked in steps: the
phases; the octaves' permutations alone, since the variance of a blurred octave over the plane is a sum over 256 numbers
(`core/seqstat.hpp`); then ln mean exp of the climate's fit over the plane, the *worth*, from the cells that carry it
(`core/gpu/jointworth.cuh`) or from tables. The desert profile
scans one gated seed in 100,000.

*Which places.* The scan pairs good cells of A with good cells of B, asks whether they meet somewhere inside the
border, and keeps the best places by a linear score (`coarse`) or by their distance from the climate of known large patches
(`view`). The terms are blurred over about the patch's radius: the climate at a point says where the target is, the mean climate around it
says where a *large* patch is. The blur is made in closed form (section 4).

*Which of those.* A look counts target cells around each place, or takes the mean chance of being the target given the broad octaves only (`soft`),
which costs less and orders the places better. The best of each world are flooded.

### Past the border

Inside the border a table cell has about 57 copies along an axis (14 with large biomes), and the scan looks at each. Past
it there are too many, but they have structure. For copy k of a column at x, stack B's coordinate is

    u(k) = (x + kP) 337/331 mod P = u(0) + k 6P/331 mod P.

Because 6 and 331 have no common factor, any 331 copies in a row put u on every point of a lattice with spacing L = P/331 (792 quarts), offset by u(0) mod L. So
once a search spans 331 copies an axis, a cell of A meets every value of B in its residue class (u mod L, v mod L), and nothing
else. The unbounded scan sorts the best cells of A and of B by residue class, finds the best sums in each class, and gets the copy
back from k = m / 6 (mod 331), m = (u - u(0)) / L. Its cost does not grow with the radius.

### Every biome at once

`engines/survey.cpp` has no gate. It asks MC-Measure's question at (0, 0) for each seed and floods the biome that is there, as far as its
estimate stays a growing share of that biome's entry in `records/`. This is slow (tens of thousands of seeds a second on a CPU), but it is an
even sample of all seeds with every biome in it, and so the data from which `python3 -m octavian calibrate` makes first
profiles.

## 3. The code

- `core/` (header-only C++20): the noise (`noise.hpp`; permutations in vector lanes, `fastinit.hpp`), the climate and the biome
  of a cell (`climate.hpp`, `biome.hpp`: a band table for the surface, distances for cave biomes, the game's biome tree on
  ties), floods (`flood.hpp`), the measure (`measure.hpp`), seed numbering and the phase gate (`gate.hpp`, AVX2), tables and world copies
  (`tables.hpp`), profiles (`profile.hpp`), run files (`runlog.hpp`).
- `core/gpu/`: the kernels. `cudagate.cu` (gate), `cudacuts.cu` (the (0, 0) stages up to the floods), `cudaseq.cu` (the choice
  of worlds), `cudatables.cu` (tables, scans, looks), `cudaflood.cu` (floods and exact counts); each with a `.h` for the engines. `gate.comp` is the gate for Vulkan;
  `gate.spv`, its compiled form, is committed so that a build needs no shader compiler.
- `engines/`: the three programs. They compile with or without CUDA (`OCTAVIAN_CUDA`).

A CPU build runs everything at (0, 0), at about a hundredth of a card's speed. For the whole world the choice of worlds, the
views and the looks exist only as kernels; a CPU build leaves them out.

**Rounding.** The CPU's noise, climates and counts are the game's to the bit, which is why `-ffp-contract=off` is needed. The
card's stages before the floods are in float and only choose; the CPU and the card may differ there in a seed right at a limit. The card's floods and
counts are exact again (below).

## 4. On the card

**The floods** (`cudaflood.cu`, `floodrule.hpp`, `rule.cuh`). A block of threads takes a seed: it makes the seed's 46 octaves in shared
memory, tests the start, and floods from a queue and a bitmap. Climates are float sums over fixed-point coordinates; a value within 0.05 (in the game's units of
1/10,000) of one of the target's thresholds is made again as the game makes it, in its order and its types, so cells and counts
are the CPU's. (Over 1.26 x 10^7 random places the largest error of the fast sums was 0.033.) The biome rule becomes a small
table for each channel, with only the thresholds that change the answer; cave biomes carry their leaves of the biome tree. There are three
kernels, which give the same counts:

- `k_low` for `lowpass` first floods: up to 12 seeds a block with one queue between them, since such a flood has a few dozen cells.
- `k_flood`, a seed a block, for many floods of 100 to 1000 cells.
- `k_tiles`, for few or large floods: a patch is cut into tiles of 8 x 8 cells and many blocks work on one patch.

**Exactly blurred tables** (`table ... exact`). Samples of an octave that are blurred afterwards alias as soon as a table's cell is as large as the octave's. But on
y = 0 an octave is a sum over lattice corners of products of a shape in x and a shape in z, and a Gaussian blur only blurs those
shapes. So the blurred octave itself is made, at any resolution, for the price of the plain one.

**Tables by lattice cells.** A table's step is a dyadic part of an octave's cell, so all of its cells have one of 1, 2, 4 or 8
fractions along an axis. A corner's gradient product times its weight is then one of 16 numbers for each fraction, made once.

**Looks are samples.** A look's count is never read as a size, so it leaves out the shift noise (12 octaves for a few
quarts of displacement) and every octave under 32 quarts: the count moves by 1 in 121 points.

**Several feeders.** Every CPU thread that feeds the card has a stream and a slot of constant memory of its own (`slots.h`), and
the gate's seeds go on to the next stage without leaving the card. The engines set `CUDA_DEVICE_MAX_CONNECTIONS` to 8 unless it is set.

**What costs time** in such kernels, in case you want to change them:

- *Shared memory has 32 banks.* Threads whose tables lie a multiple of 128 bytes apart all want the same bank at every step of a
  shuffle. Turning table k by 4k bytes made the shuffles four times faster.
- *Constant memory serves one address a warp at a time.* A table that every thread reads at its own index belongs in shared memory.
- *Doubles* run at 1/32 or 1/64 of the speed on consumer cards. One thread that makes a near-tie again takes as long as thousands of cells;
  now the whole block does it, an octave a thread, summed in the CPU's order.
- *Work dealt a cell a thread* leaves most threads idle when a flood has 20 cells in a round, so pairs of cell and octave are dealt.
- *A pass lasts as long as its longest flood.* Hence `hold`, `take` and the tiles.

**Is the card busy?** Both engines end with the share of the run in which the card ran a kernel, by stage (`cardbusy.h`), and
with the threads' waits. The shares split the time between kernels in flight at once, so they are no measure of what a stage
costs. A card call that fails ends the engine with `CARD FAILED` and exit code 3.

**Stopping.** Ctrl-C takes no new seeds, finishes what is under way (at most `drain=30` seconds) and prints the next
index: everything before it is done.

## 5. What is checked

`make check` runs:

| | |
|---|---|
| `bin/validate` | noise, climate and biomes against cubiomes, for both world types |
| `bin/gatecheck` | the AVX2 gate against its scalar form, on random gates |
| `tools/check_measure.py` | the size of random patches against MC-Measure |
| `tools/check_engines.py` | short searches by each engine, every find measured again by MC-Measure. After `make cuda` these are the card's finds |
| `tests/` | the statistics of `octavian/` |

After a change to a stage that must keep its results, run the old
and the new engine over the same seeds and compare: `python3 -m octavian equiv RUN_A RUN_B`.
