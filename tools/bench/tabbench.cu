// tools/bench/tabbench.cu: how fast each table kernel is alone (corners_of's, core/gpu/cudatables.cu), as 32-bit and as
// 16-bit tables, with and without a smaller table to add. tabbench [WORLDS]
#include "../../core/gpu/cudatables.cu"
#include <random>
using namespace octavian;
int main(int argc, char **argv) {
    const int N = argc > 1 ? atoi(argv[1]) : 128;
    std::mt19937_64 rng(5);
    std::vector<GOct> o(size_t(N) * 2);
    for (auto &q : o) {
        for (int i = 0; i < 256; i++) q.p[i] = uint8_t(i);
        std::shuffle(q.p, q.p + 256, rng);
        auto u = [&] { return double(rng() >> 11) / 9007199254740992.; };
        q.ox = u() * 256;
        q.oz = u() * 256;
        q.oy = u() * 256;
        q.iy = int(q.oy);
        q.fy = q.oy - q.iy;
        q.vy = q.fy * q.fy * q.fy * (q.fy * (q.fy * 6 - 15) + 10);
        q.oxi = int(q.ox);
        q.ozi = int(q.oz);
        q.oxf = float(q.ox - q.oxi);
        q.ozf = float(q.oz - q.ozi);
        q.fyf = float(q.fy);
        q.vyf = float(q.vy);
    }
    GOct *d;
    put(d, o);
    float *out, *small, *sums;
    const size_t most = size_t(1024) * 1024 * N;
    if (!give(out, most) || !give(small, size_t(512) * 512 * N) || !give(sums, size_t(N) * 16)) return 1;
    cudaMemset(small, 0, size_t(512) * 512 * N * 4);
    printf("%d worlds; us a table: plain | with a smaller one added | the sum of exp(tilt v) | both, each with 32 and 16 bits\n",
           N);
    CudaTablesState st;
    struct Shape {
        int K, mult;
        double sigma;
    };
    for (const Shape &q : std::vector<Shape>{{1, 4, .7},
                                             {1, 4, 1.},
                                             {1, 4, 1.6},
                                             {1, 4, 2.2},
                                             {1, 2, .7},
                                             {1, 2, 1.},
                                             {1, 2, 1.6},
                                             {1, 2, 2.2},
                                             {1, 1, .4},
                                             {1, 1, .7},
                                             {1, 1, 1.},
                                             {1, 1, 1.4},
                                             {1, 1, 1.9},
                                             {2, 1, .4},
                                             {2, 1, .7},
                                             {2, 1, 1.},
                                             {4, 1, .13},
                                             {4, 1, .4},
                                             {4, 1, .7}}) {
        CudaTerm t{};
        t.frequency = 1;
        t.weight = 1;
        t.coef = 1;
        t.blur = q.sigma;
        std::vector<CudaTerm> tv{t};
        CudaTerm *dt;
        put(dt, tv);
        const float2 *shape;
        int r;
        shape_of(&st, q.sigma, 0, shape, r);
        const int n = 256 * q.K / q.mult;
        const Corners f = corners_of(q.K, q.mult, r);
        if (!f) continue;
        printf("K %d mult %d corners %2d side %4d:", q.K, q.mult, 2 * r, n);
        for (int tilt = 0; tilt < 2; tilt++)
            for (int adds = 0; adds < 2; adds++) {
                printf(" |");
                for (int half = 0; half < 2; half++) {
                    Adds A{};
                    A.half = A.half_out = half;
                    if (adds) {
                        A.n = 1;
                        A.t[0] = small;
                        A.side[0] = n / 2;
                    }
                    double best = 1e9;
                    for (int k = 0; k < 6; k++) {
                        cudaDeviceSynchronize();
                        const auto t0 = std::chrono::steady_clock::now();
                        f<<<unsigned(N * q.K), 256>>>(1, dt, 0, 1, d, 0, shape, A, out, tilt ? 2.f : 0.f, sums);
                        cudaDeviceSynchronize();
                        best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                    }
                    printf(" %6.2f", 1e6 * best / N);
                }
            }
        puts(cudaGetLastError() == cudaSuccess ? "" : "  error");
        cudaFree(dt);
    }
}
