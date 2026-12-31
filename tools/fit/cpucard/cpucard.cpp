// tools/fit/cpucard/cpucard.cpp: CudaFlood as tools/fit/cardsample.cpp uses it, on a CPU (THREADS=1 of them): a lattice
// flood leaves out the shift and the octaves of less than two steps, the exact count (step 1) is the core's own rule.
// FLOOD_BIOME and FLOOD_Y tell it the target
#include "biome.hpp"
#include "gpu/floodrule.hpp"
#include "synth.hpp"
#include "gpu/synthrng_host.h"
#include "flood.hpp"
#include "measure.hpp"
#include <thread>
#include <atomic>
#include <memory>
#include <array>
#include <cstring>
using namespace octavian;
#include "../synthflood.hpp"
static GSynthTab TAB;
namespace octavian {
void synth_card_gate(const GSynthTab &) {}
void synth_card_cuts(const GSynthTab &) {}
void synth_card_flood(const GSynthTab &t) { TAB = t; }
struct CudaFloodState {};
bool CudaFlood::init(const FloodRule &, const std::vector<uint8_t> &, int, int, int, size_t, uint32_t) {
    st = new CudaFloodState;
    return true;
}
CudaFlood::~CudaFlood() {}
bool CudaFlood::run(const std::vector<FloodJob> &jobs, const std::vector<FloodStep> &steps,
                    const std::vector<std::pair<int, int>> &, std::vector<FloodResult> &out) {
    static const Target T(biome_id(getenv("FLOOD_BIOME")), getenv("FLOOD_Y") ? atoi(getenv("FLOOD_Y")) : 256);
    out.assign(jobs.size(), FloodResult{});
    std::atomic<size_t> at{0};
    const SynthWorld *W = reinterpret_cast<const SynthWorld *>(TAB.oct);
    std::vector<std::thread> pool;
    for (int t = 0; t < (getenv("THREADS") ? atoi(getenv("THREADS")) : 1); t++)
        pool.emplace_back([&] {
            auto s = std::make_unique<Sampler>();
            auto F = std::make_unique<Flooder>(T, 1.f);
            std::vector<uint8_t> st;
            std::vector<int> stack;
            for (size_t i; (i = at++) < jobs.size();) {
                const FloodStep &q = steps[0];
                const SynthWorld &w = W[jobs[i].index];
                if (q.step > 1) {
                    out[i].steps = 1;
                    out[i].cells[0] =
                        uint32_t(std::lround(F->flood(w, q.step, q.conn8, 1u << 30) / (q.step * double(q.step) * 16e-6)));
                    continue;
                }
                synth_fill(*s, w);
                const Area a = exact_flood([&](int x, int z) { return T.state(*s, x, z); }, 0, 0);
                out[i].steps = 1;
                out[i].cells[0] = uint32_t(a.cells);
            }
        });
    for (auto &t : pool) t.join();
    return true;
}
}
