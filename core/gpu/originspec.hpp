// core/gpu/originspec.hpp: the card's origin box test (core/gpu/cudacuts.h) for a target, host side: each noise's
// octaves flattened, origin_cell's channel order (engines/origin.cpp), the target's bounds and origin conditions.
#pragma once
#include "biome.hpp"
#include "profile.hpp"
#include "gpu/cudacuts.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>
#include <vector>

namespace octavian {
inline CudaNoiseSpec noise_spec(World w, Channel c) {
    const NoiseConfig &cf = CONFIGS[w][c];
    const OctavePlan plan(cf);
    CudaNoiseSpec n{};
    n.na = cf.a;
    n.nb = cf.b;
    n.noct = plan.n;
    n.factor = plan.factor;
    for (int j = 0; j < plan.n; j++) {
        const uint64_t *salt = octave_salt(plan.number[j]);
        n.salt[j][0] = salt[0];
        n.salt[j][1] = salt[1];
        n.frequency[j] = plan.frequency[j];
        n.weight[j] = plan.weight[j];
        n.order[j] = j;
    }
    std::stable_sort(n.order, n.order + plan.n, [&](int a, int b) { return plan.weight[a] > plan.weight[b]; });
    return n;
}
// the variance of an octave's mean over a disc line's points against its variance at a single one, from random octaves
// (kept by the line's points and the octave's frequency)
inline float disc_rho(const DiscSpec &d, double frequency) {
    static std::mutex mu;
    static std::map<std::pair<std::string, double>, float> known;
    std::lock_guard<std::mutex> l(mu);
    auto &r = known[{d.text, frequency}];
    if (r > 0) return r;
    Random g(0x6f63746176ULL, 0x646973635fULL);
    double m2 = 0, s2 = 0;
    for (int t = 0; t < 3000; t++) {
        Perlin o;
        const uint64_t a = g.next(), b = g.next();
        o.init(Random(a, b), 1, 1);
        double v = 0;
        for (const auto &q : d.points) {
            const double x = o.sample(q.first * frequency, 0, q.second * frequency);
            v += x;
            s2 += x * x / double(d.points.size());
        }
        v /= double(d.points.size());
        m2 += v * v;
    }
    return r = float(m2 / s2);
}
// with the target's rule tested too every channel is summed in full: the ones of few octaves first
inline constexpr int RULE_FIRST[5] = {0, 1, 4, 2, 3};
inline constexpr Channel ORIGIN_ORDER[5] = {Temperature, Humidity, Erosion, Continentalness, Weirdness}; // origin_cell's
// (at most 4 origin conditions: a profile with more keeps the test on the CPU). first: the channels in the card's
// order (indices into ORIGIN_ORDER; default that order): any order passes the same seeds. (Putting the channel that
// turns most seeds down first was slower on 2 of 4 targets: erosion and continentalness have more octaves.)
inline CudaOriginSpec origin_spec(const Profile &P, const Target &T, const int *first = nullptr) {
    static constexpr int qi[6] = {0, 1, 2, 3, -1, 5};
    CudaOriginSpec o{};
    o.shift = noise_spec(P.world, Shift);
    for (int k = 0; k < 5; k++) {
        const Channel c = ORIGIN_ORDER[first ? first[k] : k];
        o.axis[k] = first ? first[k] : k;
        o.ch[k] = noise_spec(P.world, c);
        o.lo[k] = T.lo[qi[c]];
        o.hi[k] = T.hi[qi[c]];
        for (const auto &oc : P.conds)
            if (oc.channel == c && o.ncond < 4) {
                o.cond_ch[o.ncond] = k;
                o.cond_le[o.ncond] = oc.le;
                o.cond_v[o.ncond] = int64_t(oc.value * 1e4);
                o.ncond++;
            }
    }
    o.phase_limit = float(P.phasecost_limit);
    std::vector<PhaseCost> terms = P.phasecost;
    std::stable_sort(terms.begin(), terms.end(), [](const PhaseCost &a, const PhaseCost &b) { return a.channel < b.channel; });
    for (const auto &t : terms) {
        const NoiseConfig &cf = CONFIGS[P.world][t.channel];
        const uint64_t *salt = octave_salt(t.octave);
        o.phase[o.nphase++] = {cf.a,
                               cf.b,
                               salt[0],
                               salt[1],
                               uint32_t(int64_t(std::floor((t.centre - std::floor(t.centre)) * 4294967296.))),
                               float(t.weight)};
    }
    for (const auto &d : P.discs) {
        CudaDiscSpec &q = o.disc[o.ndisc++];
        const OctavePlan plan(CONFIGS[P.world][d.channel]);
        for (int k = 0; k < 5; k++)
            if (ORIGIN_ORDER[first ? first[k] : k] == d.channel) q.ch = k;
        for (int oc : d.octaves) {
            const int j = plan.index_of(oc);
            if (j >= 0) {
                q.rho[q.noct] = d.blur > 0 ? 1.f : disc_rho(d, plan.frequency[j]);
                if (d.blur > 0) {
                    const double s2 = area_blur_s2(d.blur, plan.frequency[j]);
                    const AreaVar v = area_var_of(d.blur, plan.frequency[j]);
                    q.s2[q.noct] = float(s2);
                    q.tau[q.noct] = float(AREA_TAU2 / s2);
                    q.reach[q.noct] = area_blur_reach(s2);
                    q.va[q.noct] = float(v.va);
                    q.vb[q.noct] = float(v.vb);
                }
                q.j[q.noct++] = j;
            }
        }
        q.abs = d.abs;
        q.centre = float(d.centre);
        q.width = float(d.width);
        q.limit = float(d.limit);
        q.z = float(d.z);
        q.var = float(d.var);
        q.n = int(d.points.size());
        for (int i = 0; i < q.n; i++) {
            q.x[i] = float(d.points[i].first);
            q.z_[i] = float(d.points[i].second);
        }
    }
    if (!P.areas.empty()) {
        const auto pts = P.area_grid.points();
        o.narea_points = int(pts.size());
        o.area_step = float(P.area_grid.step);
        o.area_tau2 = float(AREA_TAU2);
        o.area_grid = P.area_grid.blur <= 0 ? 0 : pts.size() > 9 ? 5 : pts.size() > 1 ? 3 : 1;
        for (size_t i = 0; i < pts.size(); i++) {
            o.area_x[i] = (signed char)pts[i].first;
            o.area_z[i] = (signed char)pts[i].second;
        }
        for (const auto &c : P.area_channels) {
            CudaAreaChannel &q = o.areach[o.nareach++];
            for (int k = 0; k < 5; k++)
                if (ORIGIN_ORDER[first ? first[k] : k] == c.channel) q.ch = k;
            q.abs = c.abs;
            q.centre = float(c.centre);
            q.width = float(c.width);
            q.base = float(c.base);
        }
        for (const auto &a : P.areas) {
            const OctavePlan plan(CONFIGS[P.world][P.area_channels[a.ch].channel]);
            const double f = plan.frequency[plan.index_of(a.octave)], s2 = area_blur_s2(P.area_grid.blur, f);
            const AreaVar v = area_var_of(P.area_grid.blur, f);
            o.area_va[o.narea] = float(v.va);
            o.area_vb[o.narea] = float(v.vb);
            o.area_s2[o.narea] = float(s2);
            o.area_cells[o.narea] = float(P.area_grid.step * f);
            o.area_reach[o.narea] = area_blur_reach(s2);
            o.area[o.narea++] = {a.ch,
                                 OctavePlan(CONFIGS[P.world][P.area_channels[a.ch].channel]).index_of(a.octave),
                                 {float(a.limit[0]), float(a.limit[1])}};
        }
    }
    for (const auto &l : P.looks)
        if (o.nlook < 6) {
            CudaLookSpec &q = o.look[o.nlook++];
            for (int k = 0; k < 5; k++)
                if (ORIGIN_ORDER[first ? first[k] : k] == l.channel) q.ch = k;
            q.noct = std::min(l.octaves(), o.ch[q.ch].noct);
            q.stat = l.stat;
            q.le = l.le;
            q.value = float(l.value);
            for (int d = 0; d < 8; d++) {
                q.x[d] = float(l.radius * std::cos(d * M_PI / 4));
                q.z[d] = float(l.radius * std::sin(d * M_PI / 4));
            }
        }
    return o;
}
// the same test on the CPU, scalar
inline bool origin_box_cpu(const Profile &P, const Target &T, uint64_t seed) {
    static constexpr int qi[6] = {0, 1, 2, 3, -1, 5};
    Sampler s(seed, P.world);
    double px, pz;
    s.shifted(0, 0, px, pz);
    for (Channel c : ORIGIN_ORDER) {
        const int64_t f = fixed(float(s.get(c).sample(px, 0, pz)));
        if (f < T.lo[qi[c]] || f > T.hi[qi[c]]) return false;
        for (const auto &oc : P.conds)
            if (oc.channel == c && (oc.le ? f > int64_t(oc.value * 1e4) : f < int64_t(oc.value * 1e4))) return false;
    }
    return true;
}
}
