# Octavian

Octavian searches Minecraft Java Edition seeds for the largest patch of a biome: the largest desert, the largest cherry
grove, the largest lush cave. It looks either at the patch that holds block (0, 0), or anywhere inside the world border, or
past it. It covers all 56 overworld biomes of The Large Biomes Spreadsheet, the players' record list, and the ice caves of Minecraft
26.4, by the biome rules of 26.4, and measures a patch exactly as the spreadsheet's own tool,
[MC-Measure](https://github.com/ImAchievers/MC-Measure), does.

The name comes from the octaves of the climate noise. A large patch needs a few of the broadest octaves to lie just right,
and most of the search is about telling that from the seed for as little work as possible: a graphics card throws away
nearly every seed by its random numbers alone, before any noise is made.

- One small text file, a *profile*, holds everything that belongs to one biome. There are 57 for (0, 0), 56 for the whole
  world, and 5 sets that look for related biomes together, all tuned for the default world type.
- Two engines run the profiles, on an NVIDIA card (CUDA) or without one.
- The tools that made the profiles are here too, with [notes on how to tune one](docs/TUNING.md).

## What you need

- x86-64 with AVX2, Linux, GCC with C++20 (tested with GCC 14), make
- Python 3 with numpy, scipy and pandas for the reports and the fitting tools; pytest for the tests; openpyxl to read a newer
  copy of the spreadsheet
- for real searches an NVIDIA card and the CUDA toolkit (used on GTX 1080, GTX 1080 Ti and RTX 3060)
- without one: Vulkan's headers and loader (`libvulkan-dev`), if the (0, 0) search should use another graphics card for its
  first step

## Build

```sh
git clone --recursive https://github.com/xu-shawn/Octavian.git && cd Octavian
make -j            # the engines for the CPU (and Vulkan, where pkg-config finds it), and the measuring tools
make check         # everything against cubiomes and MC-Measure, two or three minutes
```

With an NVIDIA card, instead of or after `make`:

```sh
make -j cuda CUDA=/usr/local/cuda        # bin/origin and bin/anywhere for the card, and the fitting tools
```

`ARCH=-arch=sm_61` compiles the kernels for a named architecture instead of the card in this machine (sm_61: GTX 10xx, which
CUDA 13 no longer supports). If nvcc 12 stops with errors about `sinpi` and `cospi` in its own headers, the system's glibc
(2.41 and later) is newer than that toolkit knows: add `noexcept(true)` to the four declarations it names.

What works without an NVIDIA card:

| | CUDA | Vulkan | CPU alone |
|---|---|---|---|
| (0, 0) | everything on the card | phase gate on the card, the rest on the CPU | all profiles, slowly |
| whole world | everything on the card (past the border the scan stays on the CPU) | (as the CPU) | the profiles run, but without the choice of worlds and places that makes them fast: for trying things out |
| fronts and families (below) | yes | no | no |

## Search

```sh
# snowy slopes at (0, 0), from seed index 0, no end, on all threads. Ctrl-C stops
bin/origin profiles/sb/origin/snowy_slopes.prof 0 0 runs/slopes $(nproc) hitfloor=0.3

# the largest desert inside the world border
bin/anywhere profiles/sb/bounded/desert.prof 0 0 runs/desert $(nproc)
```

Both engines take `PROFILE START COUNT RUN_DIR THREADS [key=value ...]`. Seeds are numbered (`core/gate.hpp`); START is the
first index and COUNT how many (0: no end). When a run ends it prints the next index to start from. Two machines, or two
runs, share a search by starting far apart, 1e15 say.

A profile looks for patches near the record, which take hours or days to turn up. To see something in seconds, lower its
thresholds:

```sh
bin/origin profiles/sb/origin/snowy_slopes.prof 0 400000000 runs/try $(nproc) floodscale=0.25 candidate=1.3
```

```
CANDIDATE 9198687929380012469 0 0 256 snowy_slopes 1534464
```

is a seed, the place (x z), the height, the biome and the patch's size in blocks². `bin/mcmeasure 9198687929380012469 0 0`
measures it again. The run directory holds `candidates.txt` (these lines), `hits.csv` (every patch that was measured, with
the estimates), `progress.jsonl` and `run.json`. Then:

```sh
python3 -m octavian report runs/try --target sb/origin/snowy_slopes --x 2M,3M   # how often which size, and the time to 2M, 3M and the record
python3 -m octavian stages runs/try                                             # what each stage lets through, and its share of the time
tools/run.sh runs/a1 anywhere profiles/sb/bounded/desert.prof 0 0 runs/a1 8     # a run whose candidates MC-Measure checks as they come
```

Useful options (all of them: the heads of `engines/origin.cpp` and `engines/anywhere.cpp`; any number of a profile can be
overridden too, [docs/PROFILES.md](docs/PROFILES.md)):

| option | |
|---|---|
| `candidate=M` | report exact sizes from M million blocks² |
| `floodscale=F` | all flood thresholds F times as high |
| `hitfloor=F` | log only patches of F times the candidate size and more. Use it in every long (0, 0) search on a card, 0.3 say: without it the CPU threads that write the log hold the card back |
| `hitfine=M`, `worldlog=0` | whole world: log only patches of M million blocks² and more; no list of the worlds |
| `radius=Q` | whole world: the region searched, in quarts (4 blocks); past the border it needs a profile with `region unbounded` |
| `gpu=0` | leave the card alone |

### Several biomes at once

`bin/origin A.prof,B.prof,... ` searches every biome on the same seeds. On a CUDA card two forms make that much cheaper than
one search each:

- `A.prof,B.prof,... family=1`: up to 12 profiles share one gate, on the octaves that all of them want loud at the same
  centre. Each finds what it finds alone.
- `FRONT.prof:A.prof:B.prof`: the front only chooses the seeds, the others look at what it leaves. The sets are in
  `profiles/sb/fronts/`: `peaks` (stony, jagged, frozen), `hills` (windswept hills, gravelly hills, forest), `jungle`, `spruce`
  and `birch`. The other profiles of a set have no gate of their own: they only make sense behind their front.

```sh
D=profiles/sb/fronts/peaks
bin/origin $D/front.prof:$D/stony_peaks.prof:$D/jagged_peaks.prof:$D/frozen_peaks.prof 0 0 runs/peaks 6 hitfloor=0.5
```

A front can stand in a family (`FRONT:A:B,C.prof ... family=1`).

`bin/survey sb 0 0 runs/survey $(nproc) records/sb_origin.txt` is the plain way: no gate, every seed's patch at (0, 0),
whatever its biome is, against that biome's size in `records/`. It is also where a first profile for a new target comes from
(`python3 -m octavian calibrate`, [docs/TUNING.md](docs/TUNING.md)).

### Large biomes

The engines, the survey, the measuring tools and `calibrate` all know the large biomes world type (`world lb`), but there are
no profiles for it here. The survey is the place to start: `bin/survey lb 0 0 runs/lb $(nproc) records/lb_origin.txt`.

## Measure

```sh
bin/measure SEED X Z [LB] [Y]          # Octavian's own measure (it must agree with the next one)
bin/mcmeasure SEED X Z [LB] [Y]        # MC-Measure
```

A size is the area of the connected patch at one height (y 256 for surface biomes; -64 to 0 for caves), counted in cells of
4 x 4 blocks. For 15 land biomes a river does not cut the patch in two ([docs/DESIGN.md](docs/DESIGN.md)). The one thing no tool can match every time is an exact tie between two biomes, which
the game gives to the biome its thread found last (about one cell in 19 million).

## Layout

| path | |
|---|---|
| `core/` | header-only C++: the noise, the climate and the biome of a cell, floods, the measure, the phase gate, noise tables, profiles |
| `core/gpu/` | the CUDA kernels, and the Vulkan gate |
| `engines/` | `origin.cpp`, `anywhere.cpp`, `survey.cpp` |
| `profiles/WORLD/REGION/BIOME.prof` | the settings of every search |
| `records/` | the sizes to beat, from The Large Biomes Spreadsheet (`python3 -m octavian records SHEET.xlsx` reads a newer copy) |
| `octavian/` | Python: reports on runs, comparisons, calibration |
| `tools/` | checks and measuring; `tools/fit/`: fitting profiles; `tools/bench/`: timings of the kernels |
| `docs/` | [DESIGN](docs/DESIGN.md): how it works. [PROFILES](docs/PROFILES.md): every line a profile can have. [TUNING](docs/TUNING.md): how to make a profile better. [EVALUATION](docs/EVALUATION.md): how to tell that it is |
| `MC-Measure/` | git submodule: the reference for every size |

## License and credits

MIT ([LICENSE](LICENSE)). Octavian stands on [cubiomes](https://github.com/Cubitect/cubiomes) by Cubitect and
[MC-Measure](https://github.com/ImAchievers/MC-Measure) by ImAchievers, and on the players who keep The Large Biomes
Spreadsheet; two ideas come from [COMMISSION](https://github.com/MinecraftAtHome/COMMISSION) by MinecraftAtHome. Details:
[THIRD_PARTY.md](THIRD_PARTY.md).

Not an official Minecraft product; not approved by or associated with Mojang or Microsoft.
