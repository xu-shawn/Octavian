// core/gpugate.hpp: the GPU gate behind one interface. Built with -DOCTAVIAN_CUDA (an NVIDIA card, core/gpu/cudagate.cu)
// or -DOCTAVIAN_VULKAN (any GPU with 64-bit shader integers, core/vkgate.hpp); OCTAVIAN_GPU is then defined.
//   init(spv_path, capacity)   throws when there is no usable device
//   set(gate, scheme)          the layers to test
//   run(base, groups, per, out) indices [base, base + groups 64 per): the passing ones appended (unsorted); false when
//                              they overflowed the card's buffer (gate_all runs such a block again in halves)
//   CUDA only: set(gate, scheme, sums, limit) also the profile's phase sum on the card (card_sums)
#pragma once
#include "gate.hpp"
#if defined(OCTAVIAN_CUDA)
#include "gpu/cudagate.h"
#include <stdexcept>
#define OCTAVIAN_GPU 1
namespace octavian {
struct GpuGate {
    CudaGate g;
    std::string name;
    void init(const std::string &, uint32_t capacity) {
        const bool ok = g.init(0, capacity);
        name = g.name;
        if (!ok) throw std::runtime_error(name);
    }
    static constexpr bool card_sums = true;
    template <class Sums>
    void set(const Gate &gate, Scheme s, const Sums &sums, double limit, int mode = 0) { // Sums: {channel, octave, weight}
        std::vector<uint64_t> L, S;
        std::vector<double> W;
        for (const auto &l : gate.layers) {
            const NoiseConfig &c = CONFIGS[gate.world][l.channel];
            const uint64_t *salt = octave_salt(l.octave);
            L.insert(L.end(), {c.a, c.b, salt[0], salt[1], l.c45, l.h45});
        }
        for (const auto &t : sums) {
            const NoiseConfig &c = CONFIGS[gate.world][t.channel];
            const uint64_t *salt = octave_salt(t.octave);
            S.insert(S.end(), {c.a, c.b, salt[0], salt[1]});
            W.push_back(t.weight);
        }
        g.set(L.data(), int(gate.layers.size()),
              s == Scheme::AP         ? 0
              : s == Scheme::SPLITMIX ? 1
                                      : 2,
              S.data(), W.data(), int(W.size()), limit, mode);
    }
    // after set(): a profile's `gatesteps` line, where it has one: the gate then takes the whole phase cost and hands it on
    template <class P> void set_steps(const P &p) {
        if (p.step_half <= 0 || !p.areas.empty()) return;
        std::vector<CudaStepTerm> t;
        for (const auto &l : p.phasecost) {
            const NoiseConfig &c = CONFIGS[p.world][l.channel];
            const uint64_t *salt = octave_salt(l.octave);
            t.push_back({{c.a, c.b, salt[0], salt[1]}, l.centre, l.weight});
        }
        g.set_steps(t, p.step_half, p.step_limit[0], p.step_limit[1], p.phasecost_limit);
    }
    // a target's windows and its sum (as set() takes them), for the gate of several targets (CudaFamily)
    // Sums: {channel, octave, centre, weight}
    template <class Sums> static CudaFamilyTarget family_target(const Gate &gate, const Sums &sums, double limit, int mode) {
        CudaFamilyTarget T;
        T.limit = sums.empty() ? 1e30 : limit;
        T.mode = mode;
        std::vector<char> used(sums.size(), 0);
        auto term = [&](Channel c, int octave, double centre, double half, double weight) {
            const NoiseConfig &n = CONFIGS[gate.world][c];
            const uint64_t *salt = octave_salt(octave);
            T.terms.push_back({{n.a, n.b, salt[0], salt[1]}, centre, half, weight});
        };
        for (const auto &l : gate.layers) {
            double w = 0;
            for (size_t i = 0; i < sums.size(); i++)
                if (!used[i] && sums[i].channel == l.channel && sums[i].octave == l.octave &&
                    std::fabs(sums[i].centre - l.centre) < 1e-9) {
                    used[i] = 1;
                    w += sums[i].weight;
                }
            term(l.channel, l.octave, l.centre, l.half, w);
        }
        for (size_t i = 0; i < sums.size(); i++)
            if (!used[i]) term(sums[i].channel, sums[i].octave, sums[i].centre, .5, sums[i].weight);
        return T;
    }
    void set(const Gate &gate, Scheme s) {
        struct None {
            Channel channel;
            int octave;
            double weight;
        };
        set(gate, s, std::vector<None>{}, 0.0);
    }
    bool run(uint64_t base, uint32_t groups, uint32_t per, std::vector<uint64_t> &out) {
        return g.run(base, uint64_t(groups) * 64 * per, out);
    }
    // indices [base, base + n) through the gate and on through the cuts without leaving the card: the passing ones appended to
    // out; gated, passed: how many passed the gate, and then the cuts (halves on an overflow, as gate_all)
    template <class Cuts>
    void run_cuts(Cuts &cuts, uint64_t base, uint64_t n, std::vector<uint64_t> &out, uint64_t &gated, uint64_t &passed) {
        uint32_t found = 0;
        const uint64_t *on_card = g.run_card(base, n, found);
        if (on_card) {
            size_t p = 0;
            if (found) cuts.run_card(on_card, found, out, &p, g.cost);
            gated += found;
            passed += p;
            return;
        }
        if (n < 2 || CudaGate::failed()) return;
        run_cuts(cuts, base, n / 2, out, gated, passed);
        run_cuts(cuts, base + n / 2, n - n / 2, out, gated, passed);
    }
};
}
#elif defined(OCTAVIAN_VULKAN)
#include "vkgate.hpp"
#define OCTAVIAN_GPU 1
namespace octavian {
using GpuGate = VkGate;
}
#endif
#ifdef OCTAVIAN_GPU
namespace octavian {
// run, with a block whose passing indices overflow the card's buffer run again in halves: no index is lost
inline void gate_all(GpuGate &g, uint64_t base, uint32_t groups, uint32_t per, std::vector<uint64_t> &out) {
    const size_t mark = out.size();
    if (g.run(base, groups, per, out) || groups == 1) return;
    out.resize(mark);
    const uint32_t h = groups / 2;
    gate_all(g, base, h, per, out);
    gate_all(g, base + uint64_t(h) * 64 * per, groups - h, per, out);
}
}
#endif
