// core/look.hpp: a (0, 0) profile's 'look' lines on the CPU (core/profile.hpp; on the card: core/gpu/cudacuts.cu): the
// mean, least or largest value of one channel's coarsest octaves on a circle around the origin. The climate at the origin says
// that the origin is the target; the climate a patch's radius away says whether the patch is large.
#pragma once
#include "profile.hpp"
#include <algorithm>
#include <cmath>

namespace octavian {
// the running cost of the profile's phasecost and disc lines (core/profile.hpp) stays within every line's limit; cost:
// what it came to an octave blurred (areablur) at the points (x, z) = STEP (i, j), i and j whole; both stacks take the
// same step in lattice cells (a hundredth or two of the distance off in stack B): the sum over the lattice corners
// under the grid
inline double area_blurred(const Perlin &o, double step_cells, double s2, int i, int j, int half) {
    const double tau = AREA_TAU2 / s2, c = 1 / (6.283185307179586 * s2), x = o.ox - std::floor(o.ox), z = o.oz - std::floor(o.oz);
    const int ix = int(std::floor(o.ox)), iz = int(std::floor(o.oz)), R = area_blur_reach(s2),
              lo = -int(std::ceil(half * step_cells)) - R + 1, hi = int(std::ceil(half * step_cells)) + R;
    double v = 0;
    for (int a = lo; a <= hi; a++)
        for (int b = lo; b <= hi; b++) {
            const double u = x + i * step_cells - a, w = z + j * step_cells - b;
            const int A = o.permutation[(ix + a) & 255] + o.iy, h0 = o.permutation[(o.permutation[A & 255] + iz + b) & 255],
                      h1 = o.permutation[(o.permutation[(A + 1) & 255] + iz + b) & 255];
            v += c * std::exp(-.5 * (u * u + w * w) / s2) *
                 ((1 - o.vy) * gradient(h0, tau * u, o.fy, tau * w) + o.vy * gradient(h1, tau * u, o.fy - 1, tau * w));
        }
    return v;
}
// a disc line's blurred octave (R:g): the same with one point, the origin; sigma in quarts
inline double gauss_octave(const Perlin &o, double sigma, double frequency) {
    return area_blurred(o, 0, area_blur_s2(sigma, frequency), 0, 0, 0);
}
// all: S after every stage, the phases' first
inline bool areas_pass(const Profile &P, Sampler &s, uint64_t seed, std::vector<double> *all = nullptr) {
    uint64_t lo, hi;
    world_halves(seed, lo, hi);
    double rest = P.phase_cost(seed);
    bool ok = rest <= P.phasecost_limit;
    if (all) all->push_back(rest);
    if (!ok && !all) return false;
    const auto pts = P.area_grid.points();
    const size_t nc = P.area_channels.size();
    std::vector<double> sum(nc * pts.size(), 0.), var(nc, -1.); // var < 0: the channel is not begun
    for (int i = 0; i < int(P.areas.size()); i++) {
        const AreaStep &a = P.areas[i];
        const Channel ch = P.area_channels[a.ch].channel;
        const OctavePlan plan(CONFIGS[P.world][ch]);
        const int j = plan.index_of(a.octave);
        const AreaVar av = area_var_of(P.area_grid.blur, plan.frequency[j]);
        const double s2 = area_blur_s2(P.area_grid.blur, plan.frequency[j]);
        auto one = [&](int k) { return av.at(double(Gate::phase(lo, hi, P.world, ch, a.octave, k)) / double(PHASE_ONE)); };
        const int first = one(0) >= one(1) ? 0 : 1;
        if (var[a.ch] < 0) rest -= area_term(P.area_channels[a.ch], 0, P.area_left(lo, hi, a.ch, i, -1));
        s.build_bits(ch, (1u << j) | (1u << (9 + j)));
        for (int half = 0; half < 2; half++) {
            const int side = half ? 1 - first : first;
            const Perlin &o = s.noise[ch].octave[side][j];
            const double f = o.frequency * (side ? 337. / 331. : 1.), w = o.weight * plan.factor;
            double mean = 0;
            var[a.ch] = half ? P.area_left(lo, hi, a.ch, i + 1, -1) : P.area_left(lo, hi, a.ch, i, 1 - first);
            for (size_t p = 0; p < pts.size(); p++) {
                sum[a.ch * pts.size() + p] +=
                    w * (P.area_grid.blur > 0
                             ? area_blurred(o, P.area_grid.step * o.frequency, s2, pts[p].first, pts[p].second,
                                            pts.size() > 9   ? 2
                                            : pts.size() > 1 ? 1
                                                             : 0)
                             : o.sample(pts[p].first * P.area_grid.step * f, 0, pts[p].second * P.area_grid.step * f));
                double c = 0;
                for (size_t q = 0; q < nc; q++)
                    if (var[q] >= 0) c += area_term(P.area_channels[q], sum[q * pts.size() + p], var[q]);
                mean += std::exp(-c);
            }
            const double S = rest - std::log(mean / double(pts.size()));
            if (all) all->push_back(S);
            ok &= S <= a.limit[half];
            if (!ok && !all) return false;
        }
    }
    return ok;
}
inline bool costs_pass(const Profile &P, Sampler &s, uint64_t seed, double *cost = nullptr) {
    if (!P.gatecost_pass(seed) || !P.steps_pass(seed)) return false;
    if (!P.areas.empty()) return areas_pass(P, s, seed);
    double sum = 0;
    bool ok = true;
    if (!P.phasecost.empty()) {
        sum = P.phase_cost(seed);
        ok = sum <= P.phasecost_limit;
    }
    for (const auto &d : P.discs) {
        if (!ok && !cost) return false;
        const OctavePlan plan(CONFIGS[P.world][d.channel]);
        uint32_t want = 0;
        std::vector<int> js;
        for (int o : d.octaves) {
            const int j = plan.index_of(o);
            if (j >= 0) {
                js.push_back(j);
                want |= (1u << j) | (1u << (9 + j));
            }
        }
        s.build_bits(d.channel, want);
        const NormalNoise &N = s.noise[d.channel];
        double v = 0;
        std::vector<double> at(d.points.size(), 0.);
        for (int side = 0; side < 2; side++)
            for (int j : js) {
                const Perlin &o = N.octave[side][j];
                const double f = o.frequency * (side ? 337. / 331. : 1.);
                for (size_t i = 0; i < at.size(); i++)
                    at[i] += o.weight * plan.factor *
                             (d.blur > 0 ? gauss_octave(o, d.blur, o.frequency)
                                         : o.sample(d.points[i].first * f, 0, d.points[i].second * f));
            }
        for (double q : at) v += q / double(at.size());
        if (d.var > 0) {
            double m2 = 0;
            for (double q : at) m2 += (q - v) * (q - v) / double(at.size());
            sum += .5 * m2 / (d.var * d.var);
        }
        const double e = ((d.abs ? std::fabs(v) : v) - d.centre) / d.width;
        sum += .5 * e * e;
        ok &= sum <= d.limit;
    }
    if (cost) *cost = sum;
    return ok;
}
inline bool looks_pass(const Profile &P, Sampler &s) {
    for (const auto &l : P.looks) {
        const int k = std::min(l.octaves(), OctavePlan(CONFIGS[P.world][l.channel]).n);
        uint32_t want = 0;
        for (int j = 0; j < k; j++) want |= (1u << j) | (1u << (9 + j));
        s.build_bits(l.channel, want);
        const NormalNoise &N = s.noise[l.channel];
        double v = 0;
        for (int d = 0; d < 8; d++) {
            const double a = N.sample_part(l.radius * std::cos(d * M_PI / 4), l.radius * std::sin(d * M_PI / 4), 0, k);
            v = !d ? a : l.stat == 0 ? v + a : l.stat == 1 ? std::min(v, a) : std::max(v, a);
        }
        if (l.stat == 0) v /= 8;
        if (l.le ? v > l.value : v < l.value) return false;
    }
    return true;
}
}
