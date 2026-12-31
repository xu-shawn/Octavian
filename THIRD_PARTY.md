# Third-party code and data

| Component | Source | License | Use |
|---|---|---|---|
| MC-Measure (`MC-Measure/`, git submodule) | [xu-shawn/MC-Measure](https://github.com/xu-shawn/MC-Measure) @ `c998eec`, a fork of [ImAchievers/MC-Measure](https://github.com/ImAchievers/MC-Measure) with Minecraft 26.4's biomes | MIT, © 2026 ImAchievers | `bin/mcmeasure`: the Large Biomes spreadsheet's patch measure, the reference for every result; its biome names (`core/biome_names.hpp`) |
| Cubiomes (inside `MC-Measure/lib/`) | fork of [Cubitect/cubiomes](https://github.com/Cubitect/cubiomes) shipped with MC-Measure | MIT, © 2020 Cubitect | The biomes and climate of 26.4 (the fork's `sampleClimate264` and tree `btree264`): reference for `bin/validate`; source of `make data` |
| `core/worldgen_data.hpp` | Generated from the fork's Cubiomes by `tools/export_constants.c` (`make data`) | MIT (Cubiomes) | Minecraft 26.4 biome parameter tree and terrain-offset spline data |
| `core/measure.hpp` (block-level zoom) | Port of Cubiomes' `getVoronoiSHA` and `voronoiAccess3D` | MIT (Cubiomes) | The biome of a block, as MC-Measure picks its target |
| `records/*.txt` | The Large Biomes Spreadsheet, the players' list of record patches | | The sizes to beat, a biome a line; no seeds or names |

Algorithmic ideas adapted from [COMMISSION](https://github.com/MinecraftAtHome/COMMISSION) by MinecraftAtHome:
y-phase seed screening and scanning world translations of the periodic first noise stack. No COMMISSION code is
included.
