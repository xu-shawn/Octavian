// core/gpu/worldworth.hpp: the worlds' worth on the card (core/tables.hpp, world_worth): over the scan's own terms on
// the tables it is given, or over the profile's `worthterm` lines, which get tables of their own (two sets where a
// channel may take either sign: the worths of both signs are added up)
#pragma once
#include "cudaseq.h"
#include "cudatables.h"
#include "../blurshape.hpp"
#include "../noise.hpp"
#include "../profile.hpp"
#include "../tables.hpp"
#include <algorithm>
#include <memory>
#include <stdexcept>

namespace octavian {
inline std::vector<CudaTerm> cuda_terms(const Profile &P, const Terms &terms) {
    std::vector<CudaTerm> v;
    for (const auto &t : terms) {
        const NoiseConfig &cf = CONFIGS[P.world][t.channel];
        const OctavePlan plan(cf);
        const int j = plan.index_of(t.octave);
        if (j < 0) continue;
        const uint64_t *salt = octave_salt(t.octave);
        v.push_back({cf.a, cf.b, salt[0], salt[1], plan.frequency[j], plan.factor * plan.weight[j], t.coef, t.blur, t.exact});
    }
    return v;
}
inline int card_scheme(const Profile &P) { return P.scheme == Scheme::AP ? 0 : P.scheme == Scheme::SPLITMIX ? 1 : 2; }
struct WorldWorth {
    // by octave, then blur: the fast tables take neighbours of one octave and blur together (`first`'s TERMS count in this order)
    static Terms sorted(Terms v) {
        std::stable_sort(v.begin(), v.end(), [](const Profile::Term &a, const Profile::Term &b) {
            return a.octave != b.octave ? a.octave < b.octave : a.blur < b.blur;
        });
        return v;
    }
    CudaTables *shared = nullptr;
    int unit = 1;
    std::unique_ptr<CudaTables> own[2];
    int sets = 0;
    std::unique_ptr<CudaPairs> pairs;
    // ct: the scan's tables, made for UNIT times the scan's step (used where the profile has no worth terms; null:
    // always tables of its own)
    bool init(const Profile &P, CudaTables *ct, int ct_unit, bool fp64 = false) {
        shared = ct;
        unit = ct_unit;
        sets = 0;
        if (P.worth_tilt != 0 && P.worth_bar1 > 0) return init_pairs(P);
        if (P.worth_tilt == 0 || (ct && P.worth_terms.empty())) return true;
        unit = std::max(1, P.worth_sub);
        const int64_t period = period_of(P.worth_scores()), ra = P.screen(0) * unit, rb = P.screen(1) * unit,
                      cells = (period / std::min(ra, rb)) * (period / std::min(ra, rb));
        for (int s = 0; s < (P.worth_either >= 0 ? 2 : 1); s++, sets++) {
            own[s] = std::make_unique<CudaTables>();
            if (!own[s]->init(cuda_terms(P, sorted(P.worth_scores(s))), 0, period, ra, rb, 1,
                              P.worth_seq ? 512 : int(std::clamp<int64_t>((int64_t(200) << 20) / (24 * cells), 8, 512)),
                              card_scheme(P), fp64))
                return false;
            own[s]->by_sequences(P.worth_seq);
        }
        if (!P.worth_terms.empty() && !fp64 && !own[0]->quick(1))
            throw std::runtime_error(
                "worthterm: the card's fast tables do not take these terms at this step (at most 6 pairs of octave and blur; a step of at most 8 lattice cells)");
        return true;
    }
    // `worth .. peaks=BAR1:BAR2`: the worth terms by CudaPairs, on a grid of 256 quarts
    bool init_pairs(const Profile &P) {
        std::vector<CudaPairOct> v[2];
        const Terms T = P.worth_scores();
        if (P.worth_either < 0) throw std::runtime_error("worth .. peaks=: one channel's worth terms must be marked `either`");
        for (int s = 0; s < 2; s++) {
            for (const auto &t : T) {
                const NoiseConfig &cf = CONFIGS[P.world][t.channel];
                const OctavePlan plan(cf);
                const int j = plan.index_of(t.octave);
                if (j < 0) continue;
                const double f = plan.frequency[j], sig = t.blur * f;
                const int shift = int(std::lround(std::log2(256 * f))), r = int(std::ceil(.5 + 2.2 * sig));
                const BlurShape &B = blur_shape(sig);
                const uint64_t *salt = octave_salt(t.octave);
                const int taps = shift == 2 ? (r <= 4 ? 8 : 12) : shift == 1 ? (r <= 3 ? 6 : 8) : 2 * r;
                if (2 * r > std::max(taps, 0) || 2 * r > 12)
                    throw std::runtime_error("worth .. peaks=: too wide a blur for an octave");
                v[s].push_back({{CudaSeqStep{cf.a, cf.b, salt[0], salt[1], s, 0, 1, {}},
                                 float(P.worth_tilt * t.coef * plan.factor * plan.weight[j]), taps, B.r, BlurShape::PER,
                                 B.p0.data(), B.p1.data(), int(B.p0.size())},
                                shift});
            }
            std::stable_sort(v[s].begin(), v[s].end(), [](const CudaPairOct &a, const CudaPairOct &b) {
                auto key = [](int q) { return q == 2 ? 0 : q == 1 ? 1 : q == -1 ? 2 : 3; };
                return key(a.shift) != key(b.shift) ? key(a.shift) < key(b.shift)
                                                    : a.shift < 0 && std::fabs(a.w.k) > std::fabs(b.w.k);
            });
        }
        pairs = std::make_unique<CudaPairs>();
        if (!pairs->init(v, float(P.worth_bar1), float(P.worth_bar2), card_scheme(P)))
            throw std::runtime_error(
                "worth .. peaks=: takes the either channel's octaves of 64 and 128 quarts a cell, one of 512 and others of 256 or 512 (or no room on the card)");
        return true;
    }
    // sub: steps of the scan's tables, a multiple of the unit
    void worth(const std::vector<uint64_t> &idx, std::vector<float> &val, float tilt, int sub) {
        if (pairs) {
            if (!pairs->worth(idx, val)) throw std::runtime_error("the card failed at the worth");
            return;
        }
        if (!sets) {
            shared->worth(idx, val, tilt, sub / unit);
            return;
        }
        own[0]->worth(idx, val, tilt, sub / unit);
        if (sets == 2) {
            std::vector<float> w;
            own[1]->worth(idx, w, tilt, sub / unit);
            add(val, w);
        }
    }
    bool first(const std::vector<uint64_t> &idx, std::vector<float> &val, float tilt, int sub, int terms) {
        if (sub % unit) return false;
        if (!sets) return shared->first(idx, val, tilt, sub / unit, terms);
        if (!own[0]->first(idx, val, tilt, sub / unit, terms)) return false;
        if (sets == 2) {
            std::vector<float> w;
            if (!own[1]->first(idx, w, tilt, sub / unit, terms)) return false;
            add(val, w);
        }
        return true;
    }
    static void add(std::vector<float> &a, const std::vector<float> &b) {
        for (size_t i = 0; i < a.size(); i++) {
            const float hi = std::max(a[i], b[i]), lo = std::min(a[i], b[i]);
            a[i] = hi + std::log1p(std::exp(lo - hi));
        }
    }
};
}
