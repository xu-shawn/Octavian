// tools/bench/softbench.cpp: CudaFlood::soft against the same sum on the CPU, and its time next to the looks' (CudaFlood::share)
// usage: softbench PROFILE CUT STEP RAD [WORLDS=32] [PLACES=4096 a world]
#include "gpu/cudaflood.h"
#include "gpu/floodrule.hpp"
#include "flood.hpp"
#include "profile.hpp"
#include <chrono>
#include <random>
using namespace octavian;
int main(int argc, char **argv) {
    if (argc < 5) return 2;
    const Profile P = Profile::load(argv[1]);
    const int cut = atoi(argv[2]), step = atoi(argv[3]), rad = atoi(argv[4]), nw = argc > 5 ? atoi(argv[5]) : 32,
              np = argc > 6 ? atoi(argv[6]) : 4096;
    const Target T(P.biome, P.y);
    FloodRule R;
    std::vector<uint8_t> table;
    if (!flood_rule(T, P.world, false, R, table)) return 1;
    CudaFlood f;
    f.look_min = 32;
    if (!f.init(R, table, 1, 256, 256)) return 1;
    std::mt19937_64 g(5);
    std::vector<uint64_t> w(nw);
    for (auto &x : w) x = g() >> 8;
    std::vector<SharePlace> p;
    for (int i = 0; i < nw; i++)
        for (int k = 0; k < np; k++) p.push_back({i, int(g() % 14000000) - 7000000, int(g() % 14000000) - 7000000});
    auto time = [&](const char *n, auto &&fn) {
        double best = 1e9;
        for (int k = 0; k < 4; k++) {
            const auto t = std::chrono::steady_clock::now();
            if (!fn()) {
                printf("%s failed\n", n);
                return;
            }
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
        }
        printf("  %-28s %7.1f ns a place\n", n, best * 1e9 / double(p.size()));
    };
    std::vector<ShareResult> r;
    std::vector<int> o;
    printf("%s, cut %d, step %d, rad %d\n", P.key.c_str(), cut, step, rad);
    time("look of 25 points", [&] { return f.share(w, p, P.share_step * P.share_half / 2, 2, false, r); });
    time("look of 121 points", [&] { return f.share(w, p, P.share_step, 5, false, r); });
    time("soft area, first pass (an octave less, 37 points)",
         [&] { return f.soft(w, p, cut - 1, int(std::lround(step * (rad + .5) / 3.5)), 3, o, 1); });
    time("soft area", [&] { return f.soft(w, p, cut, step, rad, o); });
    CudaFlood::registers();
    // the CPU's: the target's leaves on the surface, the normal integral itself; for a cave biome its rule at the
    // profile's height
    const Biomes &B = Biomes::get();
    constexpr int CH[5] = {Temperature, Humidity, Continentalness, Erosion, Weirdness};
    double sd[5];
    for (int c = 0; c < 5; c++) {
        const OctavePlan q(CONFIGS[P.world][CH[c]]);
        double v = 0;
        for (int j = 0; j < q.n; j++)
            if (q.number[j] > cut) v += 2 * .0728 * q.weight[j] * q.weight[j] * q.factor * q.factor;
        sd[c] = std::max(1e-3, std::sqrt(v));
    }
    double worst = 0, mean = 0, off = 0, X = 0, Y = 0, XY = 0, D = 0;
    int n = 0;
    std::normal_distribution<double> normal;
    for (int i = 0; i < std::min(nw, 8); i++) {
        Sampler S(seed_of(Scheme::SPLITMIX, w[i]), P.world);
        S.build_all();
        for (int k = 0; k < 40; k++) {
            const SharePlace &q = p[size_t(i) * np + k];
            double sum = 0;
            int m = 0;
            for (int a = -rad; a <= rad; a++)
                for (int b = -rad; b <= rad; b++)
                    if (std::lround(std::sqrt(double(a * a + b * b))) <= rad) {
                        double v[5];
                        m++;
                        for (int c = 0; c < 5; c++) {
                            const NormalNoise &N = S.noise[CH[c]];
                            const OctavePlan pl(CONFIGS[P.world][CH[c]]);
                            int j = 0;
                            while (j < N.n && pl.number[j] <= cut) j++;
                            v[c] = N.sample_part(q.x + a * step, q.z + b * step, 0, j);
                        }
                        // (a cave biome: draws of the fine octaves)
                        if (!T.surface) {
                            int hit = 0;
                            for (int r = 0; r < 200; r++) {
                                float u[5];
                                for (int c = 0; c < 5; c++) u[c] = float(v[c] + sd[c] * normal(g));
                                hit += T.state_of(u) == 2;
                            }
                            sum += hit / 200.;
                            continue;
                        }
                        for (const Leaf &l : B.leaves)
                            if (l.biome == P.biome && l.lo[4] == 0 && !is_cave(l)) {
                                double u = 1;
                                for (int c = 0; c < 5; c++) {
                                    const int e = CH[c];
                                    const double lo = l.lo[e] <= B.surface_lo[e]
                                                          ? 0
                                                          : .5 * std::erfc(-(l.lo[e] / 1e4 - v[c]) / sd[c] / M_SQRT2),
                                                 hi = l.hi[e] >= B.surface_hi[e]
                                                          ? 1
                                                          : .5 * std::erfc(-(l.hi[e] / 1e4 - v[c]) / sd[c] / M_SQRT2);
                                    u *= hi - lo;
                                }
                                sum += u;
                            }
                    }
            const double c = sum / m, d = o[size_t(i) * np + k] / 65536.;
            worst = std::max(worst, std::fabs(c - d));
            off += c - d;
            mean += c;
            n++;
            X += c * c;
            Y += d * d;
            XY += c * d;
            D += d;
        }
    }
    printf("  against the CPU, %d places: mean %.4f, worst difference %.5f, mean difference %.5f, correlation %.4f\n", n,
           mean / n, worst, off / n, (XY - mean * D / n) / std::sqrt((X - mean * mean / n) * (Y - D * D / n)));
}
