// core/gpu/floodrule.hpp: a Target flattened for the card's floods (core/gpu/cudaflood.h), host side. A cave target keeps
// its channel bounds and the leaves its rule compares (CaveRule). For a surface target, per channel, q is cut at every
// edge of the biome tree's bands (a value on an edge belongs to the band above it), at 0 for the weirdness (the side a
// bridged river is pushed to) and around the bridged rivers' band, and the target's answer is tabulated over the
// classes; neighbouring classes with the same answers everywhere are then merged.
#pragma once
#include "biome.hpp"
#include "gpu/cudaflood.h"
#include "profile.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace octavian {
// in: T, H, E, C, W; Target::state_of for a surface target, from the q values
inline int target_state_q(const Target &T, const int64_t in[5]) {
    const Biomes &B = Biomes::get();
    int64_t q[6] = {in[0], in[1], in[3], in[2], -10000, in[4]};
    const int b = B.biome(q, true);
    if (b == T.biome) return 2;
    if (!T.bridge || !T.crossable(b) || q[5] > 500 || q[5] < -500) return 0;
    q[5] = q[5] >= 0 ? 501 : -501;
    return B.biome(q, true) == T.biome ? 1 : 0;
}
// (a card's first guess at a value's class)
inline void axis_buckets(FloodRule &R) {
    for (RuleAxis &x : R.axis)
        for (int b = 0; b < BUCKETS; b++) {
            int i = 0;
            while (i < x.n && b > 0 && x.t[i] < b * 256 - 12800 - 2) i++;
            x.low[b] = uint8_t(i);
        }
}
inline bool flood_rule(const Target &T, World w, bool bounded, FloodRule &R, std::vector<uint8_t> &table) {
    static constexpr Channel order5[5] = {Temperature, Humidity, Erosion, Continentalness, Weirdness};
    static constexpr int qi[6] = {0, 1, 2, 3, -1, 5};
    R = FloodRule{};
    R.bounded = bounded;
    for (int c = 0; c < 6; c++) {
        const NoiseConfig &cf = CONFIGS[w][c];
        const OctavePlan plan(cf);
        RuleNoise &n = R.noise[c];
        n.na = cf.a;
        n.nb = cf.b;
        n.noct = plan.n;
        n.base = R.octaves;
        R.octaves += 2 * plan.n;
        for (int j = 0; j < plan.n; j++) {
            const uint64_t *salt = octave_salt(plan.number[j]);
            rule_salt[-plan.number[j]][0] = salt[0];
            rule_salt[-plan.number[j]][1] = salt[1];
            n.weight[j] = plan.amplitude[j];
            n.log2p[j] = int8_t(-plan.number[j]);
        }
    }
    const Biomes &B = Biomes::get();
    if (!T.surface) { // (one leaf a cave target: CaveRule::decide)
        CaveRule &C = R.cave;
        C.on = 1;
        C.qy = T.qy;
        int own = 0;
        for (int i = 0; i < 6; i++) {
            C.slo[i] = B.surface_lo[i];
            C.shi[i] = B.surface_hi[i];
        }
        // the leaves in the order tree_nearest meets them
        std::vector<int> order;
        std::vector<std::pair<int, int>> todo{{0, 0}};
        while (!todo.empty()) {
            auto [node, level] = todo.back();
            todo.pop_back();
            if ((tree[node] >> 56) == 255) {
                order.push_back(node);
                continue;
            }
            int child = int(tree[node] >> 48), step;
            do { step = steps[level++]; } while (node + step >= int(std::size(tree)));
            std::vector<std::pair<int, int>> kids;
            for (int i = 0; i < children && child < int(std::size(tree)); i++, child += step) kids.push_back({child, level});
            todo.insert(todo.end(), kids.rbegin(), kids.rend());
        }
        for (const Leaf &l : B.cave_leaves) {
            if (C.n == 6) return false;
            CaveLeaf &c = C.leaf[C.n++];
            for (int i = 0; i < 6; i++) {
                c.lo[i] = l.lo[i];
                c.hi[i] = l.hi[i];
            }
            c.target = l.biome == T.biome;
            own += c.target;
            c.order = -1;
            for (size_t k = 0; k < order.size() && c.order < 0; k++) {
                const uint64_t e = tree[order[k]];
                bool same = int((e >> 48) & 255) == l.biome;
                for (int i = 0; i < 6; i++) {
                    const auto &r = parameters[(e >> (8 * i)) & 255];
                    same &= r[0] == l.lo[i] && r[1] - 1 == l.hi[i];
                }
                if (same) c.order = int(k);
            }
        }
        if (own != 1 || T.bridge) return false;
        for (int l = 1; l < C.n; l++)
            if (C.leaf[l].target) std::swap(C.leaf[0], C.leaf[l]);
        int stride = 1;
        for (int a = 0; a < 5; a++) {
            const int p = qi[order5[a]];
            R.channel[a] = order5[a];
            RuleAxis &x = R.axis[a];
            x.n = 0;
            x.dead = 0;
            x.stride = stride;
            if (T.lo[p] > -1000000) {
                x.t[x.n++] = short(T.lo[p]);
                x.dead |= 1;
            }
            if (T.hi[p] < 1000000) {
                x.t[x.n++] = short(T.hi[p] + 1);
                x.dead |= 1u << x.n;
            }
            stride *= x.n + 1;
        }
        table.assign(stride, 2);
        while (table.size() % 4) table.push_back(0);
        C.leaves_at = int(table.size());
        for (const int node : order) {
            RuleLeaf l;
            for (int i = 0; i < 6; i++) {
                const auto &r = parameters[(tree[node] >> (8 * i)) & 255];
                l.lo[i] = short(r[0]);
                l.hi[i] = short(r[1] - 1);
            }
            const uint8_t *b = reinterpret_cast<const uint8_t *>(&l);
            table.insert(table.end(), b, b + sizeof l);
        }
        axis_buckets(R);
        return true;
    }
    std::vector<int> t[5];
    std::vector<int64_t> rep[5]; // the thresholds; one q in each class
    for (int a = 0; a < 5; a++) {
        const int p = qi[order5[a]];
        R.channel[a] = order5[a];
        std::vector<int64_t> cut;
        for (const int32_t e : B.bounds[p]) cut.push_back(e);
        if (p == 5)
            for (const int e : {-500, 0, 501}) cut.push_back(e);
        for (const int64_t e : {T.lo[p], T.hi[p] + 1})
            if (e > -1000000 && e < 1000000) cut.push_back(e);
        std::sort(cut.begin(), cut.end());
        cut.erase(std::unique(cut.begin(), cut.end()), cut.end());
        std::vector<int64_t> r;
        r.push_back(cut.front() - 1000);
        for (size_t i = 0; i < cut.size(); i++)
            r.push_back(i + 1 < cut.size() ? cut[i] + (cut[i + 1] - cut[i]) / 2 : cut[i] + 1000);
        // (classes outside the target's bounds never count: one class each side)
        for (size_t i = 0; i < r.size(); i++) {
            const bool out = r[i] < T.lo[p] || r[i] > T.hi[p];
            const bool prev = i > 0 && (r[i - 1] < T.lo[p] || r[i - 1] > T.hi[p]);
            if (i > 0 && out && prev) continue;
            if (i > 0) t[a].push_back(int(cut[i - 1]));
            rep[a].push_back(r[i]);
        }
    }
    auto size = [&](int a) { return rep[a].size(); };
    std::vector<uint8_t> full(size(0) * size(1) * size(2) * size(3) * size(4));
    size_t k = 0;
    int64_t q[5];
    for (size_t e = 0; e < size(4); e++)
        for (size_t d = 0; d < size(3); d++)
            for (size_t c = 0; c < size(2); c++)
                for (size_t b = 0; b < size(1); b++)
                    for (size_t a = 0; a < size(0); a++, k++) {
                        const size_t i[5] = {a, b, c, d, e};
                        bool out = false;
                        for (int x = 0; x < 5; x++) {
                            q[x] = rep[x][i[x]];
                            const int p = qi[order5[x]];
                            out |= q[x] < T.lo[p] || q[x] > T.hi[p];
                        }
                        full[k] = out ? 0 : uint8_t(target_state_q(T, q));
                    }
    // merge neighbouring classes whose answers agree everywhere, axis by axis
    for (int a = 0; a < 5; a++) {
        size_t in = 1, outn = 1;
        for (int x = 0; x < a; x++) in *= rep[x].size();
        for (int x = a + 1; x < 5; x++) outn *= rep[x].size();
        const size_t n = rep[a].size();
        std::vector<size_t> keep{0};
        for (size_t i = 1; i < n; i++) {
            bool same = true;
            const size_t j = keep.back();
            for (size_t o = 0; o < outn && same; o++)
                same = std::equal(full.begin() + (o * n + i) * in, full.begin() + (o * n + i + 1) * in,
                                  full.begin() + (o * n + j) * in);
            if (!same) keep.push_back(i);
        }
        std::vector<uint8_t> next(in * keep.size() * outn);
        std::vector<int> nt;
        std::vector<int64_t> nr;
        for (size_t i = 0; i < keep.size(); i++) {
            if (i) nt.push_back(t[a][keep[i] - 1]);
            nr.push_back(rep[a][keep[i]]);
        }
        for (size_t o = 0; o < outn; o++)
            for (size_t i = 0; i < keep.size(); i++)
                std::copy_n(full.begin() + (o * n + keep[i]) * in, in, next.begin() + (o * keep.size() + i) * in);
        full.swap(next);
        t[a].swap(nt);
        rep[a].swap(nr);
    }
    int stride = 1;
    for (int a = 0; a < 5; a++) {
        RuleAxis &x = R.axis[a];
        if (t[a].size() > 30) return false;
        x.n = int(t[a].size());
        std::copy(t[a].begin(), t[a].end(), x.t);
        x.stride = stride;
        stride *= x.n + 1;
        x.dead = 0;
        size_t in = 1, outn = 1;
        for (int y = 0; y < a; y++) in *= rep[y].size();
        for (int y = a + 1; y < 5; y++) outn *= rep[y].size();
        for (int i = 0; i <= x.n; i++) {
            bool any = false;
            for (size_t o = 0; o < outn && !any; o++)
                for (size_t b = 0; b < in && !any; b++) any = full[(o * (x.n + 1) + i) * in + b];
            if (!any) x.dead |= 1u << i;
        }
    }
    axis_buckets(R);
    table = full;
    return true;
}
// the rule's answer from the five floats (T, H, E, C, W), as the card reads it (tools/validate's test)
inline int rule_state(const FloodRule &R, const std::vector<uint8_t> &table,
                      const float v[5]) { // (-1: a cave rule's tie, for the CPU)
    int at = 0;
    for (int a = 0; a < 5; a++) {
        const int64_t q = fixed(v[a]);
        int i = 0;
        for (int k = 0; k < R.axis[a].n; k++) i += q >= R.axis[a].t[k];
        at += i * R.axis[a].stride;
    }
    if (!R.cave.on || !table[at]) return table[at];
    for (int a = 0; a < 5; a++) {
        const int64_t q = fixed(v[a]);
        int i = 0;
        for (int k = 0; k < R.axis[a].n; k++) i += q >= R.axis[a].t[k];
        if (R.axis[a].dead >> i & 1) return 0;
    }
    const int q[6] = {int(fixed(v[0])),
                      int(fixed(v[1])),
                      int(fixed(v[3])),
                      int(fixed(v[2])),
                      int(fixed(depth_at(terrain(v[3], v[2], v[4]), R.cave.qy))),
                      int(fixed(v[4]))};
    const int sure = R.cave.decide(q, false), rough = R.cave.decide(q, true);
    // (99: the slack's answer must be the exact one)
    return rough >= 0 && rough != sure ? 99 : sure;
}
// a profile's flood for the card; min_cells: the fewest cells whose estimate reaches the flood's NEXT
inline FloodStep flood_step(const FloodSpec &f, int window, World w) {
    FloodStep s{};
    s.step = f.step;
    s.half = std::max(1, window / f.step);
    s.conn8 = f.conn8;
    s.lowpass = f.lowpass < 99;
    s.wscale = f.wscale;
    s.near = std::min({f.near, 2, s.half});
    s.contour = f.contour;
    s.mean = f.mean;
    if (f.contour > 1) {
        s.near = f.near;
        s.half = std::max(1, window / 16);
    }
    for (int c = 0; c < 6; c++) {
        const OctavePlan plan(CONFIGS[w][c]);
        int j = 0;
        while (j < plan.n && (f.lowpass >= 99 || plan.number[j] <= f.lowpass)) j++;
        s.noct[c] = std::max(1, j);
        if (f.contour > 1 && c == 5) s.noct[c] = plan.n;
    }
    const uint64_t unit = uint64_t(f.step) * f.step * 16;
    uint64_t c = uint64_t(std::max(0., f.next * 1e6 / double(unit)));
    while (c > 0 && double((c - 1) * unit) >= f.next * 1e6) c--;
    while (double(c * unit) < f.next * 1e6) c++;
    s.min_cells = uint32_t(std::min<uint64_t>(c, UINT32_MAX));
    return s;
}
inline CountStep count_step(const CountSpec &f, World w) {
    CountStep s{};
    s.step = f.step;
    s.wscale = f.wscale;
    s.checks = int(f.checks.size());
    for (int i = 0; i < s.checks; i++) {
        s.n[i] = f.checks[i].first;
        s.least[i] = f.checks[i].second;
    }
    for (int c = 0; c < 6; c++) {
        const OctavePlan plan(CONFIGS[w][c]);
        int j = 0;
        while (j < plan.n && plan.number[j] <= f.lowpass) j++;
        s.noct[c] = std::max(1, j);
    }
    return s;
}
inline std::vector<std::pair<int, int>> probe_rings(int step, int rings) { // engines/anywhere.cpp's order
    std::vector<std::pair<int, int>> out;
    for (int r = 0; r <= rings; r++)
        for (int dz = -r; dz <= r; dz++)
            for (int dx = -r; dx <= r; dx++)
                if (std::max(std::abs(dx), std::abs(dz)) == r) out.push_back({step * dx, step * dz});
    return out;
}
}
