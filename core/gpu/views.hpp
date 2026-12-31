// core/gpu/views.hpp: a profile's views as the card's scan takes them: every view a channel, a slope or a curve two
#pragma once
#include "../blurshape.hpp"
#include "../climate.hpp"
#include "../gate.hpp"
#include "../profile.hpp"
#include "cudatables.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace octavian {
// whether a view may lead the lean scan: a value (or, if the profile says so, a slope) of one blur that repeats within
// so many cells
inline bool lean_lead(const Profile &P, const Profile::View &v) {
    if (v.slope > P.lean_slopes || v.terms.empty()) return false;
    double low = 1;
    for (const auto &t : v.terms) {
        if (t.coef <= 0) return false;
        const OctavePlan plan(CONFIGS[P.world][t.channel]);
        const int j = plan.index_of(t.octave);
        if (j < 0) return false;
        low = std::min(low, plan.frequency[j]);
    }
    return 256 / low / double(P.table_r) <= P.lean_cells;
}
// only: 1 the lean scan's leading views, 0 the others, -1 all
// as: each channel's terms, for the CPU's tables
inline void views_of(const Profile &P, std::vector<CudaTerm> &terms, std::vector<CudaIdealChannel> &ch,
                     std::vector<std::vector<Profile::Term>> *as = nullptr, int only = -1) {
    for (const auto &v : P.views)
        if (only < 0 || int(lean_lead(P, v)) == only)
            for (int part = 0; part < (v.slope == 1 || v.slope == 2 ? 2 + int(v.move) : 1); part++) {
                CudaIdealChannel c{int(terms.size()), 0, 0, 0, v.centre, v.width, v.abs};
                if (as) as->push_back({});
                std::vector<std::pair<int, double>> kinds;
                if (v.slope == 0) kinds = {{0, 1.}};
                else if (v.slope == 3) kinds = {{VIEW_ENERGY, 1.}};
                else if (v.slope == 1) kinds = {{1 + part, 1.}};
                else if (part == 0) kinds = {{4, .5}, {5, -.5}};
                else if (part == 1) kinds = {{3, 1.}};
                else kinds = {{4, .5}, {5, .5}}; // (which slopes, times what)
                // (the value's own terms: the table's cells are differenced as they are packed)
                if ((v.slope == 1 || v.slope == 2) && v.fd) {
                    c.fd = v.slope == 1 ? 1 + part : 3 + part;
                    const int kind = v.slope == 1 ? 1 : part == 1 ? 3 : 4;
                    for (const auto &t : v.terms) {
                        const OctavePlan plan(CONFIGS[P.world][t.channel]);
                        const int j = plan.index_of(t.octave);
                        if (j < 0) continue;
                        const double k = plan.factor * plan.weight[j] * t.coef * std::pow(plan.frequency[j] * 1000, v.slope);
                        c.fdvar += k * k * blur_variance(blur_shape(t.blur * plan.frequency[j]), kind) * (kind == 4 ? .5 : 1.);
                    }
                    if (as)
                        for (const auto &[k2, times] : kinds)
                            for (const auto &t : v.terms) {
                                as->back().push_back(t);
                                as->back().back().slope = k2;
                                as->back().back().coef *= times;
                            }
                    kinds = {{0, 1.}};
                }
                for (const auto &[kind, times] : kinds)
                    for (const auto &t : v.terms) {
                        const NoiseConfig &cf = CONFIGS[P.world][t.channel];
                        const OctavePlan plan(cf);
                        const int j = plan.index_of(t.octave);
                        if (j < 0) throw std::runtime_error("viewterm: no such octave");
                        const uint64_t *salt = octave_salt(t.octave);
                        terms.push_back({cf.a, cf.b, salt[0], salt[1], plan.frequency[j], plan.factor * plan.weight[j],
                                         kind == VIEW_ENERGY ? std::sqrt(std::max(0., t.coef))
                                                             : times * t.coef *
                                                                   (std::pow(plan.frequency[j] * 1000,
                                                                             slope_order(kind, 0) + slope_order(kind, 1))),
                                         t.blur, t.exact, kind});
                        if (as && !c.fd) {
                            as->back().push_back(t);
                            as->back().back().slope = kind;
                            as->back().back().coef *= times;
                        }
                    }
                c.c1 = int(terms.size());
                if (v.move) {
                    c.move = 4 + part;
                    if (part == 2) c.width = 1e6;
                }
                ch.push_back(c);
            }
    const auto mv = std::find_if(P.views.begin(), P.views.end(), [](const Profile::View &v) { return v.move; });
    if (mv == P.views.end() || only >= 0) return;
    // moved views, in the order the pairs' kernel knows them: the value, its slopes and two others in a cell's first
    // word, the curves and the rest in the second
    if (as) throw std::runtime_error("view .. curve move: on the card only");
    int nth = 0, value = -1, slope = -1;
    for (const auto &v : P.views) {
        if (!v.terms.empty() && v.terms[0].channel == mv->terms[0].channel) {
            if (v.slope == 0 && !v.abs && value < 0 &&
                std::all_of(v.terms.begin(), v.terms.end(), [](const auto &t) { return t.coef > 0; }))
                value = nth;
            if (v.slope == 1 && slope < 0) slope = nth;
        }
        nth += v.slope ? 2 + int(v.move) : 1;
    }
    if (value < 0 || slope < 0)
        throw std::runtime_error("view .. curve move: needs a value view and a slope view of its channel");
    ch[value].move = 1;
    ch[slope].move = 2;
    ch[slope + 1].move = 3;
    std::vector<CudaIdealChannel> o, plain;
    for (int m = 1; m <= 3; m++)
        for (const auto &c : ch)
            if (c.move == m) o.push_back(c);
    for (const auto &c : ch)
        if (!c.move) plain.push_back(c);
    if (plain.size() < 2) throw std::runtime_error("view .. curve move: needs two more views");
    o.insert(o.end(), plain.begin(), plain.begin() + 2);
    for (int m = 4; m <= 6; m++)
        for (const auto &c : ch)
            if (c.move == m) o.push_back(c);
    o.insert(o.end(), plain.begin() + 2, plain.end());
    ch = o;
}
}
