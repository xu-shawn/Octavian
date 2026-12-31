// core/flood.hpp: patches by flood fill. pred(x, z) returns 2 (the cell counts), 1 (crossed, not counted: a bridged
// river) or 0 (outside), as Target::state does.
//   lattice_flood  on a lattice of `step` quarts inside a window of (2 half + 1)^2 samples (a dense bitmap); conn8 also
//                  steps to diagonal neighbours (for screening: a coarse 4-connected lattice cuts thin necks)
//   exact_flood    step 1, no window: tiles made as the patch reaches them (MC-Measure's count, any size, any place)
#pragma once
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace octavian {

constexpr int WORLD_QUARTS = 7499996; // the world border (+-29,999,984 blocks) in quarts

struct Area {
    uint64_t cells = 0, sampled = 0;
    int minx = 0, maxx = 0, minz = 0, maxz = 0; // quart bounds of the counted samples
    // the window's edge / the world border was reached
    bool edge = false, border = false;
};

template <class Pred>
inline Area lattice_flood(Pred &&pred, int qx, int qz, int step, int half, std::vector<uint8_t> &state, std::vector<int> &stack,
                          // (near: the target cells of (2 near + 1)^2 around the start all start it)
                          bool conn8 = false, bool bounded = true, int near = 0) {
    const int n = 2 * half + 1;
    state.assign(size_t(n) * n, 0);
    stack.clear();
    Area r;
    r.minx = r.maxx = qx;
    r.minz = r.maxz = qz;
    auto touch = [&](int i, int j) {
        if (i < 0 || j < 0 || i >= n || j >= n) {
            r.edge = true;
            return;
        }
        uint8_t &s = state[size_t(j) * n + i];
        if (s) return;
        s = 1;
        const int x = qx + (i - half) * step, z = qz + (j - half) * step;
        if (bounded && (x < -WORLD_QUARTS || x > WORLD_QUARTS || z < -WORLD_QUARTS || z > WORLD_QUARTS)) {
            r.border = true;
            return;
        }
        r.sampled++;
        const int v = pred(x, z);
        if (v == 0) return;
        s = uint8_t(1 + v);
        if (v == 2) {
            r.cells++;
            r.minx = std::min(r.minx, x);
            r.maxx = std::max(r.maxx, x);
            r.minz = std::min(r.minz, z);
            r.maxz = std::max(r.maxz, z);
        }
        stack.push_back(j * n + i);
    };
    touch(half, half);
    for (int k = 0, w = 2 * near + 1; near && k < w * w; k++) touch(half - near + k % w, half - near + k / w);
    while (!stack.empty()) {
        const int k = stack.back();
        stack.pop_back();
        const int i = k % n, j = k / n;
        touch(i - 1, j);
        touch(i + 1, j);
        touch(i, j - 1);
        touch(i, j + 1);
        if (conn8) {
            touch(i - 1, j - 1);
            touch(i + 1, j - 1);
            touch(i - 1, j + 1);
            touch(i + 1, j + 1);
        }
    }
    return r;
}

// MC-Measure's count from the cell (qx, qz): no window, no border (MC-Measure has none). max_cells: give up past it.
template <class Pred> inline Area exact_flood(Pred &&pred, int qx, int qz, uint64_t max_cells = UINT64_MAX) {
    constexpr int TB = 7, T = 1 << TB, TM = T - 1;
    std::unordered_map<int64_t, std::vector<uint8_t>> tiles;
    auto cell = [&](int x, int z) -> uint8_t & {
        const int64_t key = (int64_t(x >> TB) << 32) ^ uint32_t(z >> TB);
        auto it = tiles.find(key);
        if (it == tiles.end()) it = tiles.emplace(key, std::vector<uint8_t>(size_t(T) * T, 0)).first;
        return it->second[size_t(z & TM) * T + (x & TM)];
    };
    std::vector<std::pair<int, int>> stack;
    Area r;
    r.minx = r.maxx = qx;
    r.minz = r.maxz = qz;
    auto touch = [&](int x, int z) {
        uint8_t &s = cell(x, z);
        if (s) return;
        s = 1;
        r.sampled++;
        const int v = pred(x, z);
        if (v == 0) return;
        s = uint8_t(1 + v);
        if (v == 2) {
            r.cells++;
            r.minx = std::min(r.minx, x);
            r.maxx = std::max(r.maxx, x);
            r.minz = std::min(r.minz, z);
            r.maxz = std::max(r.maxz, z);
        }
        stack.push_back({x, z});
    };
    touch(qx, qz);
    while (!stack.empty() && r.cells < max_cells) {
        const auto [x, z] = stack.back();
        stack.pop_back();
        touch(x - 1, z);
        touch(x + 1, z);
        touch(x, z - 1);
        touch(x, z + 1);
    }
    if (!stack.empty()) r.edge = true;
    return r;
}
}
