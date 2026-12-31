#!/usr/bin/env python3
"""tools/fit/synth_cat.py OUT M IN.bin...: M worlds of each file of synthetic worlds (core/synth.hpp), evenly spread through it, one after another in OUT:
world k of OUT comes from file k // M (files with fewer worlds are left out and named on stderr)."""
import struct, sys
out, m, ins = sys.argv[1], int(sys.argv[2]), sys.argv[3:]; body, head = [], None
for p in ins:
    with open(p, 'rb') as f:
        magic, (n, biome, y, size) = f.read(8), struct.unpack('<4i', f.read(16))
        if magic[:7] != b'OCTSYN1' or n < m: print(f'{p}: left out ({n} worlds)', file=sys.stderr); continue
        head = head or (biome, y, size); data = f.read()
        body += [data[size * (q * n // m): size * (q * n // m + 1)] for q in range(m)]
with open(out, 'wb') as f: f.write(b'OCTSYN1\0' + struct.pack('<4i', len(body), *head) + b''.join(body))
print(len(body) // m)
