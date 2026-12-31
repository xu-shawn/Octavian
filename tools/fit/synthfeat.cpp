// tools/fit/synthfeat.cpp: what every octave looks like, blurred, at the patches of synthetic worlds
// (tools/fit/cardsample.cpp), and over their worlds at random.
// usage: synthfeat FILE.bin COARSE W1,W2,.. [n=2000] [slopes=0] [jitter=0] [part=I:N] [anchor=0] > features.csv
// (W: blurs in patch radii, sqrt(area / pi); jitter: the values at a point up to so many quarts off the centroid in x
// and z, as the scan's grid may be;
// anchor: not the centroid, which a crooked patch need not hold, but the cell with the most of the patch in a box of so
// many radii around it)
// Per world, octave and stack one line: world, channel, octave, stack, y-phase, then for each blur the value (times the
// noise's factor and weight) at the patch's centroid, and of the same at n random places the means and the covariances
// (upper triangle by rows)
#include "measure.hpp"
#include "synth.hpp"
#include <cstring>
#include <fstream>
#include <string>
#include <memory>
using namespace octavian;
static double g0(int side) { return side ? 337. / 331. : 1.; }
struct Quad {
    std::vector<double> d, w;
};
static Quad quad(double s) {
    Quad q;
    if (s <= 0) {
        q.d = {0};
        q.w = {1};
        return q;
    }
    double t = 0;
    for (int i = -5; i <= 5; i++) {
        q.d.push_back(i * .5 * s);
        q.w.push_back(std::exp(-.125 * i * i));
        t += q.w.back();
    }
    for (double &w : q.w) w /= t;
    return q;
}
static double blurred(const Perlin &o, double x, double z, double scale, const Quad &q) {
    double v = 0;
    for (size_t i = 0; i < q.d.size(); i++)
        for (size_t j = 0; j < q.d.size(); j++)
            v += q.w[i] * q.w[j] * o.sample((x + q.d[i]) * scale * o.frequency, 0, (z + q.d[j]) * scale * o.frequency);
    return v;
}
// the blurred octave's slope along x and z, times `radius`
// and its curvature's two parts that say nothing of the value: half of xx - zz, and xz, times `radius` squared
static void slope(const Perlin &o, double x, double z, double scale, const Quad &q, double sigma, double radius, double *g) {
    for (int k = 0; k < 4; k++) g[k] = 0;
    for (size_t i = 0; i < q.d.size(); i++)
        for (size_t j = 0; j < q.d.size(); j++) {
            const double v =
                q.w[i] * q.w[j] * o.sample((x + q.d[i]) * scale * o.frequency, 0, (z + q.d[j]) * scale * o.frequency);
            g[0] += v * q.d[i];
            g[1] += v * q.d[j];
            g[2] += v * (q.d[i] * q.d[i] - q.d[j] * q.d[j]) / 2;
            g[3] += v * q.d[i] * q.d[j];
        }
    const double c = radius / (sigma * sigma);
    g[0] *= c;
    g[1] *= c;
    g[2] *= c * c;
    g[3] *= c * c;
}
int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(
            stderr,
            "usage: synthfeat FILE COARSE W1,W2,.. [n=2000] [jitter=QUARTS] [anchor=RADII] [radius=QUARTS (default: each patch's own)] [slopes=1] [exact=M (only worlds whose exact patch, in the list next to FILE, has M million blocks)] [most=WORLDS] [part=K:N]\n");
        return 2;
    }
    const SynthFile S = synth_load(argv[1]);
    const int step = atoi(argv[2]);
    std::vector<double> W;
    for (const char *q = argv[3]; *q;) {
        char *e;
        W.push_back(strtod(q, &e));
        q = *e ? e + 1 : e;
    }
    int n = 2000;
    double jitter = 0, anchor = 0, fixed = 0, exact = 0;
    long most = 1 << 30;
    bool slopes = false;
    int part = 0, parts = 1;
    for (int i = 4; i < argc; i++)
        if (!strcmp(argv[i], "slopes=1")) slopes = true;
        else if (!strncmp(argv[i], "n=", 2)) n = atoi(argv[i] + 2);
        else if (!strncmp(argv[i], "jitter=", 7)) jitter = atof(argv[i] + 7);
        else if (!strncmp(argv[i], "anchor=", 7)) anchor = atof(argv[i] + 7);
        else if (!strncmp(argv[i], "radius=", 7)) fixed = atof(argv[i] + 7);
        else if (!strncmp(argv[i], "exact=", 6)) exact = atof(argv[i] + 6);
        else if (!strncmp(argv[i], "most=", 5)) most = atol(argv[i] + 5);
        else if (!strncmp(argv[i], "part=", 5)) sscanf(argv[i] + 5, "%d:%d", &part, &parts);
    const Target T(S.biome, S.y);
    Random R(12345 + part);
    std::vector<uint8_t> st;
    std::vector<int> stack;
    std::vector<size_t> use;
    for (size_t i = 0; i < S.worlds.size(); i++) use.push_back(i);
    if (exact > 0) { // (the sampler's list next to FILE: a world a line, in order)
        std::string p = argv[1], l;
        p = p.substr(0, p.rfind('.')) + ".csv";
        std::ifstream in(p);
        std::vector<double> e;
        std::getline(in, l);
        while (std::getline(in, l)) {
            const auto at = l.find(',');
            e.push_back(at == std::string::npos ? 0 : atof(l.c_str() + at + 1));
        }
        if (e.size() != S.worlds.size()) {
            fprintf(stderr, "%s does not list the worlds of %s\n", p.c_str(), argv[1]);
            return 2;
        }
        std::vector<size_t> k;
        for (const size_t i : use)
            if (e[i] >= exact) k.push_back(i);
        use = k;
    }
    if (long(use.size()) > most) {
        std::vector<size_t> k;
        for (long i = 0; i < most; i++) k.push_back(use[size_t(i) * use.size() / size_t(most)]);
        use = k;
    }
    for (size_t u = size_t(part); u < use.size(); u += size_t(parts)) {
        const size_t i = use[u];
        auto s = std::make_unique<Sampler>();
        synth_fill(*s, S.worlds[i]);
        double sx = 0, sz = 0;
        long m = 0;
        std::vector<std::pair<int, int>> cell;
        lattice_flood(
            [&](int x, int z) {
                const int v = T.state(*s, x, z);
                if (v == 2) {
                    sx += x;
                    sz += z;
                    m++;
                    cell.push_back({x, z});
                }
                return v;
            },
            0, 0, step, 8000 / step, st, stack, true, false);
        if (!m) continue;
        // (a patch with thin necks is flooded in part: its own radius is then no scale to fit lines of a profile to)
        const double radius = fixed > 0 ? fixed : std::sqrt(double(m) * step * step / M_PI);
        // the cell with the most of the patch in a box of anchor radii around it
        if (anchor > 0) {
            const int h = int(anchor * radius);
            std::pair<int, int> best = cell[0];
            long top = -1;
            double far = 0;
            for (const auto &c : cell) {
                long k = 0;
                for (const auto &d : cell) k += std::abs(c.first - d.first) <= h && std::abs(c.second - d.second) <= h;
                const double e = std::hypot(c.first - sx / m, c.second - sz / m);
                if (k > top || (k == top && e < far)) {
                    top = k;
                    best = c;
                    far = e;
                }
            }
            sx = double(best.first) * m;
            sz = double(best.second) * m;
        }
        const double cx = sx / m + (2 * R.uniform() - 1) * jitter, cz = sz / m + (2 * R.uniform() - 1) * jitter;
        printf("P,%zu,%.1f,%.1f,%.1f\n", i, cx, cz, radius);
        for (int c : {0, 1, 2, 3, 5}) {
            const NormalNoise &N = s->noise[c];
            const OctavePlan plan(CONFIGS[SB][c]);
            for (int j = 0; j < plan.n && plan.number[j] <= -5; j++) {
                const double k = plan.weight[j] * plan.factor;
                const size_t nb = W.size();
                std::vector<Quad> q;
                for (double w : W) q.push_back(quad(w * radius));
                for (int side = 0; side < 2; side++) {
                    const Perlin &a = N.octave[side][j];
                    const double g = side ? 337. / 331. : 1.;
                    printf("O,%zu,%d,%d,%d,%.4f", i, c, plan.number[j], side, a.fy);
                    for (size_t w = 0; w < nb; w++) printf(",%.5f", k * blurred(a, cx, cz, g, q[w]));
                    std::vector<double> mean(nb, 0), cov(nb * nb, 0), v(nb);
                    for (int t = 0; t < n; t++) {
                        const double x = R.uniform() * 256 / a.frequency, z = R.uniform() * 256 / a.frequency;
                        for (size_t w = 0; w < nb; w++) {
                            v[w] = k * blurred(a, x, z, g, q[w]);
                            mean[w] += v[w] / n;
                        }
                        for (size_t w = 0; w < nb; w++)
                            for (size_t u = w; u < nb; u++) cov[w * nb + u] += v[w] * v[u] / n;
                    }
                    for (size_t w = 0; w < nb; w++) printf(",%.5f", mean[w]);
                    for (size_t w = 0; w < nb; w++)
                        for (size_t u = w; u < nb; u++) printf(",%.4g", cov[w * nb + u] - mean[w] * mean[u]);
                    puts("");
                    // S lines: world, channel, octave, stack, then a blur the slopes along x and z at the place (times
                    // the radius), and their variance over the world; C lines: the same of the curvatures
                    if (slopes) {
                        std::vector<double> at(4 * nb), sq(2 * nb, 0);
                        for (size_t w = 0; w < nb; w++) slope(a, cx, cz, g0(side), q[w], W[w] * radius, radius, &at[4 * w]);
                        for (int t = 0; t < n; t++) {
                            const double x = R.uniform() * 256 / a.frequency, z = R.uniform() * 256 / a.frequency;
                            for (size_t w = 0; w < nb; w++) {
                                double g[4];
                                slope(a, x, z, g0(side), q[w], W[w] * radius, radius, g);
                                for (int u = 0; u < 2; u++)
                                    sq[2 * w + u] += (g[2 * u] * g[2 * u] + g[2 * u + 1] * g[2 * u + 1]) / (2 * n);
                            }
                        }
                        for (int u = 0; u < 2; u++) {
                            printf("%c,%zu,%d,%d,%d", u ? 'C' : 'S', i, c, plan.number[j], side);
                            for (size_t w = 0; w < nb; w++)
                                printf(",%.5f,%.5f,%.4g", k * at[4 * w + 2 * u], k * at[4 * w + 2 * u + 1],
                                       k * k * sq[2 * w + u]);
                            puts("");
                        }
                    }
                }
            }
        }
        fflush(stdout);
    }
}
