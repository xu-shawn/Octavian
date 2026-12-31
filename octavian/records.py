"""The sizes to beat: records/{sb,lb}_{origin,bounded}.txt, one biome a line, 'BIOME BLOCKS2 Y' (Y: the height the size is
measured at), taken from The Large Biomes Spreadsheet by `python3 -m octavian records SPREADSHEET.xlsx`.

Keys here are targets, WORLD/REGION/BIOME: sb (default world type) or lb (large biomes); origin (the patch that holds (0, 0)) or
bounded (inside the world border); the biome's id name (snowy_slopes)."""
from __future__ import annotations

import os
import re

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'records')
SHEETS = {'Overworld': ('sb', 'bounded'), 'Overworld Large Biomes': ('lb', 'bounded'),
          'Overworld at 0,0': ('sb', 'origin'), 'Overworld Large Biomes at 0,0': ('lb', 'origin')}


def biome_key(name: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', name.strip().lower()).strip('_')


def build(xlsx: str) -> dict:
    """The spreadsheet's four overworld sheets: columns Biome and Blocks^2; the height is 256 unless a note says y=..."""
    import openpyxl
    wb = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
    out = {}
    for sheet, (world, region) in SHEETS.items():
        rows = list(wb[sheet].iter_rows(values_only=True))
        head = [str(h).strip() if h is not None else '' for h in rows[0]]
        name, size = head.index('Biome'), head.index('Blocks^2')
        for r in rows[1:]:
            try:
                blocks = int(float(str(r[size]).strip()))
            except (ValueError, IndexError):
                continue
            if not r[name]:
                continue
            note = re.search(r'y\s*=\s*(-?\d+)', ' '.join(str(c) for c in r if isinstance(c, str)), re.I)
            biome = biome_key(str(r[name]))
            out[f'{world}/{region}/{biome}'] = {'biome': biome, 'blocks2': blocks, 'y': int(note.group(1)) if note else 256}
    # a patch at (0, 0) is a patch anywhere too: an entry below the (0, 0) one is out of date and takes its size
    for key, rec in out.items():
        world, region, biome = key.split('/')
        at_origin = out.get(f'{world}/origin/{biome}')
        if region == 'bounded' and at_origin:
            rec['blocks2'] = max(rec['blocks2'], at_origin['blocks2'])
    return out


def write(table: dict, folder: str = FOLDER):
    os.makedirs(folder, exist_ok=True)
    for world, region in SHEETS.values():
        recs = sorted((r for k, r in table.items() if k.startswith(f'{world}/{region}/')), key=lambda r: r['biome'])
        with open(os.path.join(folder, f'{world}_{region}.txt'), 'w') as f:
            f.writelines(f'{r["biome"]} {r["blocks2"]} {r["y"]}\n' for r in recs)


def load(folder: str = FOLDER) -> dict:
    out = {}
    for world, region in SHEETS.values():
        path = os.path.join(folder, f'{world}_{region}.txt')
        for line in open(path) if os.path.exists(path) else []:
            biome, blocks, y = line.split()
            out[f'{world}/{region}/{biome}'] = {'biome': biome, 'blocks2': int(blocks), 'y': int(y)}
    return out


def record_of(target: str, folder: str = FOLDER) -> dict | None:
    """The record of WORLD/REGION/BIOME; an unbounded target falls back to its bounded record."""
    table = load(folder)
    world, region, biome = target.split('/')
    return table.get(target) or (table.get(f'{world}/bounded/{biome}') if region == 'unbounded' else None)
