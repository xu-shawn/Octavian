// tools/fit/worthfit.cpp: the terms of the joint worth refitted by maximum likelihood on the finds of a run, on the card.
// usage: worthfit PROFILE DATA [from=.6,.7] [rounds=5] [more=1] [base=40000] [KEY=VALUE ...]
// DATA (tools/fit/worthdata.py makes it from a run's worlds.csv and hits.csv): for every world the run scanned its
// index (uint64), its largest find over the X aimed at (float, 0: none) and how many worlds it stands for (float). The
// run should have chosen its worlds loosely (joint= some five times as loose as a search wants), or the fit sees
// nothing but the best.
// The finds of a size are taken to come with exp(W) in a world of joint worth W, W a function of each term's tilt and
// blur. Fisher scoring on one half of the worlds (derivatives by differences on the card, one joint worth a world and a
// parameter; the half variances of octaves, `trait` lines, loud or quiet, are fitted with them); the other half says
// what it is worth: the gain in log likelihood a find, and how many of the finds the best 3, 10 and 30% of the worlds
// hold, before and after. more=1: octaves that no term has yet are tested one by one (score test) and taken in where
// they tell something.
#include "gpu/seqscreen.hpp"
#include "gpu/cudatables.h"
#include <chrono>
#include <cstdio>
using namespace octavian;
// spread: the octave's part of the exponent, a standard deviation in nats, with the tilt's sign
struct T1 {
    Channel channel;
    int octave;
    double spread, blur;
};
struct Trait1 {
    Channel channel;
    int octave;
    double alpha, blur;
};
struct Worlds {
    std::vector<uint64_t> idx;
    std::vector<float> size, many;
}; // many: worlds it stands for
static double unit_of(const Profile &P, const T1 &t) {
    const OctavePlan plan(CONFIGS[P.world][t.channel]);
    const int j = plan.index_of(t.octave);
    return P.worth_tilt * plan.factor * plan.weight[j] * std::sqrt(blur_variance(blur_shape(t.blur * plan.frequency[j]), 0));
}
static double cells(const Profile &P, const T1 &t) {
    const OctavePlan plan(CONFIGS[P.world][t.channel]);
    return t.blur * plan.frequency[plan.index_of(t.octave)];
}
static std::string lead_of(const T1 &t) { return std::string(1, CHANNEL_NAMES[t.channel][0]) + std::to_string(t.octave); }
struct Fit {
    Profile P;
    SeqScreen &S;
    long runs = 0;
    bool ok = true;
    bool worth(const std::vector<T1> &T, const std::vector<uint64_t> &idx, std::vector<float> &w) {
        Profile Q = P;
        Q.worth_terms.clear();
        for (const auto &t : T) {
            Profile::Term x;
            x.channel = t.channel;
            x.octave = t.octave;
            x.coef = t.spread / unit_of(P, t);
            x.blur = t.blur;
            x.exact = true;
            Q.worth_terms.push_back(x);
        }
        runs++;
        if (!S.init_joint(Q)) return false;
        return S.joint(idx, w);
    }
};
// the half variance of an octave of each world under the trait's blur, both stacks: what a `trait` line's ALPHA multiplies
static bool half_of(const Profile &P, const Trait1 &t, const std::vector<uint64_t> &idx, std::vector<float> &h) {
    std::vector<CudaSeqStep> st;
    const OctavePlan plan(CONFIGS[P.world][t.channel]);
    const int j = plan.index_of(t.octave);
    if (j < 0) return false;
    const double k = plan.factor * plan.weight[j];
    for (int side = 0; side < 2; side++)
        st.push_back(SeqScreen::step_of(
            P, SeqScreen::Octave{t.channel, t.octave, side, {}, {{k * k, std::min(4.5, t.blur * plan.frequency[j])}}, 0}, false,
            true));
    CudaSeq Q;
    return Q.init(st, SeqScreen::scheme_of(P), 1u << 16) && Q.total(idx, h);
}
// ln likelihood a find: mean over the finds of b W less ln mean exp(b W), at the best b
static double like(const std::vector<float> &w, const Worlds &D, double from, double &b, double *se = nullptr) {
    double top = -1e30, n = 0, mean = 0;
    for (size_t i = 0; i < w.size(); i++) {
        top = std::max(top, double(w[i]));
        if (D.size[i] >= from) {
            n++;
            mean += w[i];
        }
    }
    mean /= std::max(1., n);
    double lo = -1, hi = 6, all = 0, mu = 0, v = 0, z = 0;
    for (size_t i = 0; i < w.size(); i++) all += D.many[i];
    for (int k = 0; k < 50; k++) {
        b = (lo + hi) / 2;
        z = mu = v = 0;
        for (size_t i = 0; i < w.size(); i++) {
            const double e = D.many[i] * std::exp(b * (w[i] - top));
            z += e;
            mu += e * w[i];
            v += e * w[i] * w[i];
        }
        mu /= z;
        (mu < mean ? lo : hi) = b;
    }
    if (se) *se = 1 / std::sqrt(std::max(1., n) * std::max(1e-9, v / z - mu * mu));
    return b * (mean - top) - std::log(z / all);
}
// of the finds, in the best SHARE of the worlds
static double held(const std::vector<float> &w, const Worlds &D, double from, double share) {
    std::vector<uint32_t> o(w.size());
    double all = 0, n = 0, in = 0, at = 0;
    for (size_t i = 0; i < o.size(); i++) {
        o[i] = uint32_t(i);
        all += D.many[i];
        n += D.size[i] >= from;
    }
    std::sort(o.begin(), o.end(), [&](uint32_t x, uint32_t y) { return w[x] > w[y]; });
    for (uint32_t i : o) {
        at += D.many[i];
        if (at > share * all) break;
        in += D.size[i] >= from;
    }
    return in / std::max(1., n);
}
int main(int argc, char **argv) {
    if (argc < 3) {
        puts("worthfit PROFILE DATA [from=.6,.7] [rounds=5] [more=1] [base=40000] [KEY=VALUE ...]");
        return 2;
    }
    Profile P = Profile::load(argv[1]);
    std::vector<double> from{.6, .7};
    int rounds = 5, more = 1;
    size_t base = 40000;
    for (int i = 3; i < argc; i++) {
        const std::string a = argv[i];
        if (a.rfind("from=", 0) == 0) {
            from.clear();
            std::stringstream s(a.substr(5));
            std::string x;
            while (std::getline(s, x, ',')) from.push_back(std::stod(x));
        } else if (a.rfind("rounds=", 0) == 0) rounds = std::stoi(a.substr(7));
        else if (a.rfind("more=", 0) == 0) more = std::stoi(a.substr(5));
        else if (a.rfind("base=", 0) == 0) base = size_t(std::stod(a.substr(5)));
        else if (!P.set(argv[i])) {
            fprintf(stderr, "unknown %s\n", argv[i]);
            return 2;
        }
    }
    Worlds D[2];
    {
        FILE *f = fopen(argv[2], "rb");
        if (!f) {
            puts("no DATA");
            return 1;
        }
        struct {
            uint64_t i;
            float s, m;
        } r;
        struct Rec {
            uint64_t first;
            float second, many;
        };
        std::vector<Rec> all;
        size_t finds = 0;
        while (fread(&r, 16, 1, f) == 1) {
            all.push_back({r.i, r.s, r.m});
            finds += all.back().second >= from[0];
        }
        fclose(f);
        const double thin = std::min(1., 2. * double(base) / std::max<double>(1, double(all.size() - finds)));
        const size_t most = 6000;
        const double keep = std::min(1., 2. * double(most) / std::max<double>(1, double(finds)));
        for (const auto &x : all) {
            const uint64_t h = (x.first * 0x9e3779b97f4a7c15ULL) >> 20;
            Worlds &W = D[h & 1];
            const double u = double((h >> 1) & 0xffffff) / double(1 << 24);
            const bool find = x.second >= from[0];
            const double q = find && x.second < from.back() ? keep : find ? 1 : thin;
            if (u >= q) continue;
            W.idx.push_back(x.first);
            W.size.push_back(x.second);
            W.many.push_back(float(x.many / q));
        }
        printf("%zu worlds, %zu finds of %.2f X and more; %zu and %zu worlds in the two halves\n", all.size(), finds, from[0],
               D[0].idx.size(), D[1].idx.size());
    }
    std::vector<Trait1> A0;
    for (const auto &t : P.traits) A0.push_back({t.channel, t.octave, t.alpha, t.blur});
    P.traits.clear();
    P.seqtraits.clear();
    SeqScreen S;
    S.joint_least = 0;
    if (P.seq_keep <= 0) P.seq_keep = .01;
    if (!S.init(P)) {
        puts("the sequences do not start");
        return 1;
    }
    P.worth_either = -1;
    Fit F{P, S};
    std::vector<T1> T0;
    for (const auto &t : P.worth_scores()) {
        const OctavePlan plan(CONFIGS[P.world][t.channel]);
        if (plan.index_of(t.octave) < 0) continue;
        T1 x{t.channel, t.octave, 0, t.blur};
        x.spread = t.coef * unit_of(P, x);
        T0.push_back(x);
    }
    std::vector<float> w0[2];
    for (int h = 0; h < 2; h++)
        if (!F.worth(T0, D[h].idx, w0[h])) {
            puts("no joint worth for these terms");
            return 1;
        }
    printf("%s\n", S.joint_text.c_str());
    // half variances: the profile's trait lines and every octave near the lead's, in nats a standard deviation (sd: of
    // the number that a line's ALPHA multiplies)
    struct Half {
        Trait1 t;
        double sd = 1, a = 0, se = 0;
        bool on = false;
        std::vector<float> h[2];
    };
    std::vector<Half> A;
    { // the lead, the points a cell and the bar stay what they are, or the differences would jump
        size_t l = 0;
        const std::string t = S.joint_text;
        for (size_t i = 0; i < T0.size(); i++)
            if (t.find("worth " + lead_of(T0[i])) != std::string::npos) l = i;
        F.P.joint_lead = lead_of(T0[l]);
        const size_t c = t.find('(');
        F.P.joint_side = int(std::lround(std::sqrt(std::stod(t.substr(c + 1)))));
        F.P.joint_bar = std::stod(t.substr(t.find("bar ") + 4));
        std::swap(T0[0], T0[l]);
        printf("lead %s\n", F.P.joint_lead.c_str());
    }
    {
        std::vector<Trait1> c = A0;
        const int o0 = T0[0].octave;
        for (Channel ch : {Temperature, Humidity, Continentalness, Erosion, Weirdness}) {
            const OctavePlan plan(CONFIGS[P.world][ch]);
            for (int j = 0; j < plan.n; j++) {
                const int o = plan.number[j];
                bool had = o < o0 - 2 || o > std::min(-6, o0 + 3);
                for (const auto &t : A0) had |= t.channel == ch && t.octave == o;
                if (!had) c.push_back({ch, o, 0, std::min(T0[0].blur, 1 / plan.frequency[j])});
            }
        }
        for (const auto &t : c) {
            Half x;
            x.t = t;
            if (!half_of(P, t, D[0].idx, x.h[0]) || !half_of(P, t, D[1].idx, x.h[1])) {
                puts("a half variance failed");
                return 1;
            }
            double m = 0, q = 0;
            for (float v : x.h[0]) {
                m += v;
                q += double(v) * v;
            }
            m /= double(x.h[0].size());
            x.sd = std::sqrt(std::max(1e-12, q / double(x.h[0].size()) - m * m));
            for (auto &g : x.h)
                for (float &v : g) v = float((v - m) / x.sd);
            x.a = t.alpha * x.sd;
            x.on = t.alpha != 0;
            A.push_back(x);
        }
        for (int h = 0; h < 2; h++)
            for (const auto &x : A)
                if (x.a != 0)
                    for (size_t i = 0; i < w0[h].size(); i++) w0[h][i] += float(x.a) * x.h[h][i];
    }
    auto full = [&](const std::vector<T1> &T, int h, std::vector<float> &w) {
        if (!F.worth(T, D[h].idx, w)) return false;
        for (const auto &x : A)
            if (x.on)
                for (size_t i = 0; i < w.size(); i++) w[i] += float(x.a) * x.h[h][i];
        return true;
    };
    auto lines = [&](const std::vector<T1> &T) {
        for (const auto &t : T)
            printf("  worthterm %s %d %.4g blur=%.0f      # %.2f nats, %.2f cells\n", CHANNEL_NAMES[t.channel], t.octave,
                   t.spread / unit_of(P, t), t.blur, t.spread, cells(P, t));
        for (const auto &x : A)
            if (x.on)
                printf("  trait %s %d %.4g blur=%.0f      # %.2f nats\n", CHANNEL_NAMES[x.t.channel], x.t.octave, x.a / x.sd,
                       x.t.blur, x.a);
    };
    puts("the profile's:");
    lines(T0);
    auto judge = [&](const std::vector<T1> &T, const char *name) {
        std::vector<float> w;
        if (!full(T, 1, w)) return;
        for (double f : {.6, .7, .8}) {
            if (f < from[0] - 1e-9) continue;
            double b0, b1, s0, s1, n = 0;
            for (float x : D[1].size) n += x >= f;
            if (n < 6) continue;
            const double l0 = like(w0[1], D[1], f, b0, &s0), l1 = like(w, D[1], f, b1, &s1);
            printf(
                "  %s, the other half, %.0f finds of %.1f X: ln likelihood a find %.3f > %.3f (%+.3f), b %.2f +- %.2f > %.2f +- %.2f; finds in the best 3 | 10 | 30%% of the worlds %.3f %.3f %.3f > %.3f %.3f %.3f\n",
                name, n, f, l0, l1, l1 - l0, b0, s0, b1, s1, held(w0[1], D[1], f, .03), held(w0[1], D[1], f, .1),
                held(w0[1], D[1], f, .3), held(w, D[1], f, .03), held(w, D[1], f, .1), held(w, D[1], f, .3));
        }
        fflush(stdout);
    };
    // one threshold after the other, each from where the last came out
    std::vector<T1> T = T0;
    const size_t N = D[0].idx.size();
    for (const double f : from) {
        double finds = 0;
        for (float x : D[0].size) finds += x >= f;
        if (finds < 60) {
            printf("%.2f X: %.0f finds, too few\n", f, finds);
            continue;
        }
        // of W by each spread, then by the ln of each blur
        auto derive = [&](const std::vector<T1> &T, std::vector<std::vector<float>> &d, std::vector<float> &w) {
            d.assign(2 * T.size(), {});
            if (!full(T, 0, w)) return false;
            std::vector<float> a, b;
            for (size_t k = 0; k < 2 * T.size(); k++) {
                std::vector<T1> U = T;
                const size_t q = k % T.size();
                const double h = k < T.size() ? .12 : .06;
                auto go = [&](double s, std::vector<float> &v) {
                    U = T;
                    if (k < T.size()) U[q].spread += s * h;
                    else U[q].blur *= std::exp(s * h);
                    return F.worth(U, D[0].idx, v);
                };
                if (!go(1, a) || !go(-1, b)) {
                    d[k].clear();
                    continue;
                }
                d[k].resize(N);
                for (size_t i = 0; i < N; i++) d[k][i] = float((a[i] - b[i]) / (2 * h));
            }
            for (const auto &x : A)
                if (x.on) d.push_back(x.h[0]);
            return true;
        };
        // of the ln likelihood, and Fisher's information
        auto grade = [&](const std::vector<std::vector<float>> &d, const std::vector<float> &w, std::vector<double> &g,
                         std::vector<double> &H) {
            const size_t K = d.size();
            std::vector<double> m(K, 0.), e(K, 0.);
            H.assign(K * K, 0.);
            g.assign(K, 0.);
            double Z = 0, top = -1e30;
            for (float x : w) top = std::max(top, double(x));
            for (size_t i = 0; i < N; i++) {
                const double p = D[0].many[i] * std::exp(w[i] - top), y = D[0].size[i] >= f ? D[0].many[i] : 0;
                Z += p;
                if (p < 1e-9 && !y) continue;
                for (size_t k = 0; k < K; k++)
                    if (!d[k].empty()) {
                        e[k] += p * d[k][i];
                        m[k] += y * d[k][i];
                        if (p >= 1e-7)
                            for (size_t l = 0; l <= k; l++)
                                if (!d[l].empty()) H[k * K + l] += p * d[k][i] * d[l][i];
                    }
            }
            double Y = 0;
            for (size_t i = 0; i < N; i++)
                if (D[0].size[i] >= f) Y += D[0].many[i];
            for (size_t k = 0; k < K; k++) {
                e[k] /= Z;
                g[k] = m[k] - Y * e[k];
            }
            for (size_t k = 0; k < K; k++)
                for (size_t l = 0; l <= k; l++) {
                    H[k * K + l] = Y * (H[k * K + l] / Z - e[k] * e[l]);
                    H[l * K + k] = H[k * K + l];
                }
        };
        auto solve = [](std::vector<double> H, std::vector<double> g, std::vector<double> &se) {
            const size_t K = g.size();
            std::vector<double> I(K * K, 0.);
            for (size_t k = 0; k < K; k++) I[k * K + k] = 1;
            for (size_t p = 0; p < K; p++) {
                const double x = H[p * K + p];
                for (size_t l = 0; l < K; l++) {
                    H[p * K + l] /= x;
                    I[p * K + l] /= x;
                }
                for (size_t q = 0; q < K; q++)
                    if (q != p) {
                        const double y = H[q * K + p];
                        for (size_t l = 0; l < K; l++) {
                            H[q * K + l] -= y * H[p * K + l];
                            I[q * K + l] -= y * I[p * K + l];
                        }
                    }
            }
            std::vector<double> s(K, 0.);
            se.assign(K, 0.);
            for (size_t k = 0; k < K; k++) {
                se[k] = std::sqrt(std::max(0., I[k * K + k]));
                for (size_t l = 0; l < K; l++) s[k] += I[k * K + l] * g[l];
            }
            return s;
        };
        std::vector<double> se;
        auto climb = [&](int most) {
            double lam = 0, last = -1e30;
            std::vector<T1> good = T;
            std::vector<double> step, ga;
            auto alphas = [&] {
                std::vector<double> v;
                for (const auto &x : A) v.push_back(x.a);
                return v;
            };
            ga = alphas();
            for (int r = 0; r < most; r++) {
                std::vector<std::vector<float>> d;
                std::vector<float> w;
                std::vector<double> g, H;
                if (!derive(T, d, w)) {
                    T = good;
                    for (size_t k = 0; k < A.size(); k++) A[k].a = ga[k];
                    break;
                }
                double one = 0;
                {
                    double top = -1e30, Z = 0, all = 0, m = 0, n = 0;
                    for (float x : w) top = std::max(top, double(x));
                    for (size_t i = 0; i < N; i++) {
                        Z += D[0].many[i] * std::exp(w[i] - top);
                        all += D[0].many[i];
                        if (D[0].size[i] >= f) {
                            m += D[0].many[i] * (w[i] - top);
                            n += D[0].many[i];
                        }
                    }
                    one = m / n - std::log(Z / all);
                }
                if (one < last - 1e-4) {
                    for (size_t k = 0; k < T.size(); k++) {
                        T[k].spread = (T[k].spread + good[k].spread) / 2;
                        T[k].blur = std::sqrt(T[k].blur * good[k].blur);
                    }
                    for (size_t k = 0; k < A.size(); k++) A[k].a = (A[k].a + ga[k]) / 2;
                    lam = lam ? lam * 4 : 1;
                    printf("  round %d: %.4f, less than before: half the step back\n", r + 1, one);
                    last -= 1e-4;
                    continue;
                }
                // (loose priors: 4 nats a spread, half an e-fold a blur, from where it stands)
                const bool flat = one < last + 2e-4 && r > 1;
                last = one;
                good = T;
                ga = alphas();
                grade(d, w, g, H);
                const size_t K = g.size(), n = T.size();
                std::vector<double> G = g, HH = H;
                for (size_t k = 0; k < K; k++) {
                    const double prior = k < n ? 1 / (4. * 4.) : k < 2 * n ? 1 / (.5 * .5) : 1 / (2. * 2.);
                    HH[k * K + k] += prior * (1 + lam) + 1e-6 + (d[k].empty() ? 1e12 : 0);
                }
                step = solve(HH, G, se);
                printf("  round %d: ln likelihood a find %.4f;", r + 1, one);
                for (size_t k = 0; k < n; k++)
                    printf(" %s %.2f+-%.2f @%.0f", lead_of(T[k]).c_str(), T[k].spread, se[k], T[k].blur);
                {
                    size_t k = 2 * n;
                    for (auto &x : A)
                        if (x.on) {
                            x.se = se[k++];
                            if (std::fabs(x.a) > 2.5 * x.se)
                                printf(" [%s %.2f+-%.2f]", lead_of({x.t.channel, x.t.octave, 0, 0}).c_str(), x.a, x.se);
                        }
                }
                puts("");
                fflush(stdout);
                if (flat) break;
                {
                    size_t k = 2 * n;
                    for (auto &x : A)
                        if (x.on) x.a += std::clamp(step[k++], -.8, .8);
                }
                for (size_t k = 0; k < n; k++) {
                    T[k].spread += std::clamp(step[k], -.8, .8);
                    T[k].blur *= std::exp(std::clamp(step[n + k], -.2, .2));
                    const double c = cells(P, T[k]),
                                 hi = k                     ? 4.2
                                      : F.P.joint_side == 1 ? 2.4
                                      : F.P.joint_side == 2 ? 1.55
                                                            : 1.12,
                                 lo = k                     ? .3
                                      : F.P.joint_side == 4 ? .3
                                                            : .77 / F.P.joint_side;
                    if (c > hi) T[k].blur *= hi / c;
                    if (c < lo) T[k].blur *= lo / c;
                }
            }
        };
        printf("finds of %.2f X and more (%.0f):\n", f, finds);
        climb(rounds);
        judge(T, "terms refitted");
        for (auto &x : A) x.on = true;
        climb(rounds);
        for (auto &x : A)
            if (std::fabs(x.a) < 2.5 * x.se) {
                x.on = false;
                x.a = 0;
            }
        climb(rounds);
        judge(T, "with half variances");
        if (more) { // octaves without a term: the score test at a spread of nothing
            std::vector<std::vector<float>> d;
            std::vector<float> w;
            if (!derive(T, d, w)) return 1;
            const int o0 = T[0].octave;
            struct C {
                T1 t;
                double z;
                std::vector<float> d;
            };
            std::vector<C> cand;
            for (Channel c : {Temperature, Humidity, Continentalness, Erosion, Weirdness}) {
                const OctavePlan plan(CONFIGS[P.world][c]);
                for (int j = 0; j < plan.n; j++) {
                    const int o = plan.number[j];
                    bool had = false;
                    for (const auto &t : T) had |= t.channel == c && t.octave == o;
                    if (had || o < o0 - 2 || o > std::min(-6, o0 + 3)) continue;
                    T1 t{c, o, 0, T[0].blur};
                    double at = cells(P, t);
                    if (at > 3) t.blur *= 3 / at;
                    if (at < .3) t.blur *= .3 / at;
                    std::vector<T1> U = T;
                    U.push_back(t);
                    std::vector<float> a, b;
                    U.back().spread = .25;
                    if (!full(U, 0, a)) continue;
                    U.back().spread = -.25;
                    if (!full(U, 0, b)) continue;
                    std::vector<float> x(N);
                    for (size_t i = 0; i < N; i++) x[i] = (a[i] - b[i]) * 2;
                    d.push_back(x);
                    std::vector<double> g, H;
                    grade(d, w, g, H);
                    const size_t K = g.size();
                    for (size_t k = 0; k < K; k++) H[k * K + k] += 1e-3 + (d[k].empty() ? 1e12 : 0);
                    for (size_t k = 0; k + 1 < K; k++) g[k] = 0;
                    std::vector<double> s, se2;
                    s = solve(H, g, se2);
                    cand.push_back({t, s[K - 1] / se2[K - 1], {}});
                    cand.back().t.spread = s[K - 1];
                    d.pop_back();
                }
            }
            std::sort(cand.begin(), cand.end(), [](const C &x, const C &y) { return std::fabs(x.z) > std::fabs(y.z); });
            printf("  octaves without a term (their spread by one step, in its standard errors):");
            for (const auto &c : cand) printf(" %s %.2f (%.1f)", lead_of(c.t).c_str(), c.t.spread, c.z);
            puts("");
            size_t n = 0;
            for (const auto &c : cand)
                if (std::fabs(c.z) > 3.5 && T.size() < 10 && n < 3) {
                    T.push_back(c.t);
                    T.back().spread = std::clamp(c.t.spread, -1., 1.);
                    n++;
                }
            if (n) {
                climb(rounds);
                judge(T, "with more octaves");
            }
        }
        lines(T);
        {
            std::vector<float> w;
            double b, s;
            if (full(T, 1, w))
                for (double g : {.6, .7, .8}) {
                    double n = 0;
                    for (float x : D[1].size) n += x >= g;
                    if (n >= 12) {
                        like(w, D[1], g, b, &s);
                        printf("  b at %.1f X %.2f +- %.2f\n", g, b, s);
                    }
                }
        }
        fflush(stdout);
    }
    printf("%ld joint worths of all worlds\n", F.runs);
    return 0;
}
