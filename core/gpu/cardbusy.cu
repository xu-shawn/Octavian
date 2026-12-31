// core/gpu/cardbusy.cu: see cardbusy.h.
#include "cardbusy.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <vector>

namespace octavian {
namespace {
// an event whose time (s) is known: intervals are measured from it (a float of ms: a new one every minute keeps them sharp)
struct Base {
    cudaEvent_t e = nullptr;
    double at = 0;
};
struct Interval {
    double b, e;
    int stage;
};
std::mutex mu;
std::shared_ptr<Base> base;
std::chrono::steady_clock::time_point began;
std::vector<cudaEvent_t> spare;
std::vector<Interval> list;
CardBusy total;
double swept = 0;
long unread = 0;
const bool off_ = getenv("OCTAVIAN_NO_BUSY") != nullptr;
const char *const NAME[CARD_STAGES] = {"gate",   "cuts and origin", "floods", "finer floods and exact",
                                       "screen", "tables",          "scan",   "share"};

void sweep(double to) { // (under mu) adds the union of the intervals up to `to`
    std::sort(list.begin(), list.end(), [](const Interval &a, const Interval &b) { return a.b < b.b; });
    std::vector<std::pair<double, int>> edge;
    for (const auto &i : list) {
        const double b = std::max(i.b, swept), e = std::min(i.e, to);
        if (e > b) {
            edge.push_back({b, i.stage});
            edge.push_back({e, ~i.stage});
        }
    }
    std::sort(edge.begin(), edge.end());
    int n[CARD_STAGES] = {}, all = 0;
    double at = 0;
    for (const auto &x : edge) {
        if (all) {
            const double d = x.first - at;
            total.busy += d;
            for (int s = 0; s < CARD_STAGES; s++) total.stage[s] += d * n[s] / all;
        }
        at = x.first;
        const int s = x.second >= 0 ? x.second : ~x.second, d = x.second >= 0 ? 1 : -1;
        n[s] += d;
        all += d;
    }
    list.erase(std::remove_if(list.begin(), list.end(), [&](const Interval &i) { return i.e <= to; }), list.end());
    for (const auto &x : edge) swept = std::max(swept, x.first);
    if (to < 1e17) swept = std::max(swept, to);
}
struct Group {
    cudaEvent_t a, b;
    std::shared_ptr<Base> from;
    int stage;
}; // a thread's group of kernels
struct Mine {
    std::vector<Group> closed;
    Group now{};
    cudaStream_t stream = nullptr;
    bool open = false;
    void read(bool last = false) { // (what the card has not finished yet stays for the next time)
        std::vector<Group> later;
        for (Group &g : closed) {
            float x = 0, y = 0;
            const cudaError_t r0 = cudaEventElapsedTime(&x, g.from->e, g.a), r1 = cudaEventElapsedTime(&y, g.from->e, g.b);
            if (r0 == cudaErrorNotReady || r1 == cudaErrorNotReady) {
                cudaGetLastError();
                if (!last && closed.size() < 4096) {
                    later.push_back(g);
                    continue;
                }
            } // (it must not read as a failed card)
            std::lock_guard<std::mutex> l(mu);
            bool kept = false;
            if (r0 == cudaSuccess && r1 == cudaSuccess) {
                const double t0 = g.from->at + 1e-3 * x, t1 = g.from->at + 1e-3 * y;
                list.push_back({t0, t1, g.stage});
                // (the old one's event stays: a few bytes a minute)
                if (t0 > base->at + 60) {
                    base = std::make_shared<Base>();
                    base->e = g.a;
                    base->at = t0;
                    kept = true;
                }
                // (groups of the last 20 s may still be on their way)
                if (list.size() >= 8192) {
                    double m = 0;
                    for (const auto &i : list) m = std::max(m, i.e);
                    sweep(m - 20);
                }
            } else unread++;
            if (!kept) spare.push_back(g.a);
            spare.push_back(g.b);
        }
        closed.swap(later);
    }
    ~Mine() { read(true); }
};
thread_local Mine mine;
cudaEvent_t take() {
    if (!spare.empty()) {
        cudaEvent_t e = spare.back();
        spare.pop_back();
        return e;
    }
    cudaEvent_t e = nullptr;
    return cudaEventCreate(&e) == cudaSuccess ? e : nullptr;
}
void begin(int stage, cudaStream_t stream) {
    {
        std::lock_guard<std::mutex> l(mu);
        if (!base) {
            auto b = std::make_shared<Base>();
            b->e = take();
            if (!b->e || cudaEventRecord(b->e) != cudaSuccess || cudaEventSynchronize(b->e) != cudaSuccess) return;
            base = b;
            began = std::chrono::steady_clock::now();
        }
        mine.now = {take(), take(), base, stage};
    }
    mine.stream = stream;
    mine.open = mine.now.a && mine.now.b && cudaEventRecord(mine.now.a, stream) == cudaSuccess;
}
}

void card_on(int stage, void *stream) {
    if (off_ || mine.open) return;
    mine.read();
    begin(stage, static_cast<cudaStream_t>(stream));
}
void card_off() {
    if (mine.open) {
        mine.open = false;
        if (cudaEventRecord(mine.now.b, mine.stream) == cudaSuccess) mine.closed.push_back(mine.now);
    }
}
void card_next(int stage) {
    if (!mine.open) return;
    card_off();
    begin(stage, mine.stream);
}
CardBusy card_busy(bool last) {
    std::lock_guard<std::mutex> l(mu);
    if (!base) return total;
    const double now = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    sweep(last ? 1e18 : now - 5);
    CardBusy b = total;
    b.upto = last ? now : std::max(0., now - 5);
    return b;
}
std::string card_line(const CardBusy &now, const CardBusy &before, double seconds) {
    seconds = std::max(seconds > 0 ? seconds : now.upto - before.upto, 1e-9);
    char s[64];
    snprintf(s, sizeof s, "card busy %.1f%%", 100 * (now.busy - before.busy) / seconds);
    std::string o = s;
    bool any = false;
    for (int i = 0; i < CARD_STAGES; i++)
        if (now.stage[i] > 0) {
            snprintf(s, sizeof s, "%s%s %.1f%%", any ? ", " : ": ", NAME[i], 100 * (now.stage[i] - before.stage[i]) / seconds);
            o += s;
            any = true;
        }
    if (unread) o += " (" + std::to_string(unread) + " groups not timed)";
    return o;
}
}
