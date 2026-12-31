// tools/fit/gateplan.cpp: one limit on all y-phases (a phasecost line) in place of a whole-world profile's phase
// windows, and the shares of `seq` and `joint` that go with it, reckoned from worlds of an open gate.
// usage: gateplan PROFILE SCANMS [b=.9] [secs=40] [KEY=VALUE ...]     SCANMS: what one world costs behind the screens
//                                                                     (tables, scan, looks, floods), in ms of the card.
//                                                                     The profile needs worth terms that
// the joint worth takes (seq .. and joint .. lines; as options seq=.01 joint=.05).
// 1. Worlds with no gate at all that pass a very strict share of the sequences, each with its joint worth W: a find is
//    taken to come with exp(b W). 2. How such worlds' phases differ from any seed's: weights w of
// Σ w s(2d) over the octaves and both stacks (d the phase's distance from .5 or 0, s(t) = t²(3 - 2t)), by maximum
// likelihood against real seeds (so the phases tied to each other in one noise are counted once).
// 3. The same again from worlds within a loose limit of that cost, some fifty times as many. 4. For a row of limits:
//    the gate's time a seed as it runs, the share it leaves, and the shares of seq and joint that
// give the most exp(b W) an hour on one half of the worlds; the other half says what they give, against today's profile
// run and valued the same way.
#include "gpu/seqscreen.hpp"
#include "gpu/cudatables.h"
#include <chrono>
#include <cstdio>
using namespace octavian;
using Clock = std::chrono::steady_clock;
static double secs(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
constexpr uint64_t BLOCK = 1ull << 26, BASE = 1ull << 41;
struct Term {
    Channel channel;
    int octave;
    double w = 0, se = 0;
};
static double curve(double v, double centre) {
    double d = std::fabs(v - centre);
    d = 2 * std::min(d, 1 - d);
    return d * d * (3 - 2 * d);
}
// a seed's s(2d) from .5, both stacks added, a number a term
static void phases_of(const Profile &P, const std::vector<Term> &T, uint64_t seed, float *out) {
    uint64_t lo, hi;
    world_halves(seed, lo, hi);
    for (size_t k = 0; k < T.size(); k++) {
        double x = 0;
        for (int s = 0; s < 2; s++)
            x += curve(double(Gate::phase(lo, hi, P.world, T[k].channel, T[k].octave, s)) / double(PHASE_ONE), .5);
        out[k] = float(x);
    }
}
// t: the terms' numbers, a row a world; n: how many worlds it stands for (of the weaker ones only one in THIN is kept)
struct Sample {
    std::vector<uint64_t> idx;
    std::vector<float> sum, w, n;
    std::vector<float> t;
    uint64_t gated = 0, seeds = 0;
    double time = 0, joint = 0;
};
static bool take(const Profile &J, GpuGate &gg, SeqScreen &S, const std::vector<Term> &T, double for_secs, size_t most, Sample &A,
                 int thin = 1) {
    if (J.phasecost.empty()) gg.set(J.gate, J.scheme);
    else gg.set(J.gate, J.scheme, J.phasecost_sums(), J.phasecost_limit, 1);
    WorldWorth none;
    Profile Q = J;
    if (!S.init(Q) || !S.calibrate(Q, gg, none, BLOCK, 12) || !S.joint_on) return false;
    printf("  %s\n", S.text.c_str());
    fflush(stdout);
    const auto t0 = Clock::now();
    uint64_t at = BASE;
    float strong = -1e30f;
    size_t done = 0;
    while (secs(t0) < for_secs && A.idx.size() < most) {
        if (!S.feed(gg, at, BLOCK, A.idx, A.sum, A.gated)) return false;
        at += BLOCK;
        if (thin == 1) continue;
        if (strong < -1e29f) {
            if (A.sum.size() < 20000) continue;
            std::vector<float> q = A.sum;
            std::nth_element(q.begin(), q.begin() + long(q.size() / 25), q.end(), std::greater<float>());
            strong = q[q.size() / 25];
        }
        size_t q = done;
        for (size_t i = done; i < A.idx.size(); i++)
            if (A.sum[i] >= strong || ((A.idx[i] * 0x9e3779b97f4a7c15ULL) >> 40) % uint64_t(thin) == 0) {
                A.idx[q] = A.idx[i];
                A.sum[q] = A.sum[i];
                A.n.push_back(A.sum[i] >= strong ? 1.f : float(thin));
                q++;
            }
        A.idx.resize(q);
        A.sum.resize(q);
        done = q;
    }
    if (A.n.size() < A.idx.size()) A.n.resize(A.idx.size(), 1.f);
    A.time = secs(t0);
    A.seeds = at - BASE;
    const auto t1 = Clock::now();
    if (A.idx.empty() || !S.joint(A.idx, A.w)) return false;
    A.joint = secs(t1) / double(A.idx.size());
    const size_t n = A.idx.size(), K = T.size();
    A.t.resize(n * K);
    std::vector<std::thread> pool;
    std::atomic<size_t> next{0};
    for (int k = 0; k < 4; k++)
        pool.emplace_back([&] {
            for (size_t a; (a = next.fetch_add(4096)) < n;)
                for (size_t i = a; i < std::min(n, a + 4096); i++)
                    phases_of(J, T, uint64_t(seed_of(J.scheme, A.idx[i])), &A.t[i * K]);
        });
    for (auto &p : pool) p.join();
    return true;
}
// maximum likelihood of density ~ exp(-w t) against the seeds of `bg` (rows of K), worlds weighed by v: Newton
static bool fit(std::vector<Term> &T, const std::vector<float> &t, const std::vector<double> &v, const std::vector<float> &bg,
                std::vector<char> &use) {
    const size_t K = T.size(), n = v.size(), m = bg.size() / K;
    std::vector<double> mean(K, 0.);
    double all = 0, sq = 0;
    for (size_t i = 0; i < n; i++) {
        all += v[i];
        sq += v[i] * v[i];
        for (size_t k = 0; k < K; k++) mean[k] += v[i] * t[i * K + k];
    }
    for (double &x : mean) x /= all;
    const double ess = all * all / sq;
    std::vector<double> H(K * K), g(K), c(m), inv(K * K);
    for (int go = 0; go < 40; go++) {
        double Z = 0;
        for (size_t j = 0; j < m; j++) {
            double e = 0;
            for (size_t k = 0; k < K; k++)
                if (use[k]) e -= T[k].w * bg[j * K + k];
            Z += c[j] = std::exp(e);
        }
        std::vector<double> E(K, 0.);
        std::fill(H.begin(), H.end(), 0.);
        for (size_t j = 0; j < m; j++)
            for (size_t k = 0; k < K; k++) {
                const double x = c[j] / Z * bg[j * K + k];
                E[k] += x;
                for (size_t l = 0; l <= k; l++) H[k * K + l] += x * bg[j * K + l];
            }
        for (size_t k = 0; k < K; k++)
            for (size_t l = 0; l <= k; l++) {
                H[k * K + l] -= E[k] * E[l];
                H[l * K + k] = H[k * K + l];
            }
        for (size_t k = 0; k < K; k++) {
            g[k] = use[k] ? E[k] - mean[k] - 1e-4 * T[k].w : 0;
            for (size_t l = 0; l < K; l++)
                if (!use[k] || !use[l]) H[k * K + l] = k == l;
            H[k * K + k] += 1e-4;
        }
        std::vector<double> a = H;
        std::fill(inv.begin(), inv.end(), 0.);
        for (size_t k = 0; k < K; k++) inv[k * K + k] = 1; // (Gauss, the matrix is positive)
        for (size_t p = 0; p < K; p++) {
            const double d = a[p * K + p];
            for (size_t l = 0; l < K; l++) {
                a[p * K + l] /= d;
                inv[p * K + l] /= d;
            }
            for (size_t q = 0; q < K; q++)
                if (q != p) {
                    const double f = a[q * K + p];
                    for (size_t l = 0; l < K; l++) {
                        a[q * K + l] -= f * a[p * K + l];
                        inv[q * K + l] -= f * inv[p * K + l];
                    }
                }
        }
        double most = 0;
        for (size_t k = 0; k < K; k++) {
            double d = 0;
            for (size_t l = 0; l < K; l++) d += inv[k * K + l] * g[l];
            d = std::clamp(d, -1.5, 1.5);
            if (use[k]) {
                T[k].w += d;
                most = std::max(most, std::fabs(d));
            }
        }
        if (most < 1e-5) break;
    }
    for (size_t k = 0; k < K; k++) T[k].se = use[k] ? std::sqrt(inv[k * K + k] / ess) : 0;
    printf("  (as many as %.0f worlds of equal weight)\n", ess);
    return true;
}
// (from 0 instead of .5: s(2d) turns to 1 - s(2d))
static double cost_of(const std::vector<Term> &T, const float *t) {
    double c = 0;
    for (size_t k = 0; k < T.size(); k++) c += T[k].w > 0 ? T[k].w * t[k] : -T[k].w * (2 - t[k]);
    return c;
}
static std::string line_of(const std::vector<Term> &T, double limit) {
    char b[96];
    snprintf(b, sizeof b, "phasecost %.3f", limit);
    std::string s = b;
    for (const auto &t : T)
        if (t.w != 0) {
            snprintf(b, sizeof b, " %s %d %s %.2f", CHANNEL_NAMES[t.channel], t.octave, t.w > 0 ? "0.5" : "0", std::fabs(t.w));
            s += b;
        }
    return s;
}
static void set_gate(Profile &J, const std::vector<Term> &T, double limit) { // the limit and the windows it implies
    J.gate.layers.clear();
    J.phasesum.clear();
    J.phasecost.clear();
    J.phasecost_limit = limit;
    J.gate.world = J.world;
    for (const auto &t : T)
        if (t.w != 0) {
            const double w = std::fabs(t.w), c = t.w > 0 ? .5 : 0;
            J.phasecost.push_back({t.channel, t.octave, c, w});
            double h = .5;
            if (w > limit) {
                double lo = 0, hi = 1;
                for (int i = 0; i < 40; i++) {
                    const double x = (lo + hi) / 2;
                    (x * x * (3 - 2 * x) * w < limit ? lo : hi) = x;
                }
                h = hi / 2;
            }
            if (h < .4999) J.gate.add(t.channel, t.octave, c, h);
        }
}
int main(int argc, char **argv) {
    if (argc < 3) {
        puts("gateplan PROFILE SCANMS [b=.9] [secs=40] [KEY=VALUE ...]");
        return 2;
    }
    Profile P = Profile::load(argv[1]);
    const double scan = 1e-3 * std::atof(argv[2]);
    double b = .9, len = 40;
    for (int i = 3; i < argc; i++) {
        const std::string a = argv[i];
        if (a.rfind("b=", 0) == 0) b = std::stod(a.substr(2));
        else if (a.rfind("secs=", 0) == 0) len = std::stod(a.substr(5));
        else if (!P.set(argv[i])) {
            fprintf(stderr, "unknown %s\n", argv[i]);
            return 2;
        }
    }
    GpuGate gg;
    gg.init("", 1u << 23);
    std::vector<Term> T;
    for (const auto &t : P.worth_scores()) {
        bool had = false;
        for (const auto &x : T) had |= x.channel == t.channel && x.octave == t.octave;
        const OctavePlan plan(CONFIGS[P.world][t.channel]);
        if (!had && plan.index_of(t.octave) >= 0) T.push_back({t.channel, t.octave});
    }
    for (const auto &t : P.seqtraits.empty() ? P.traits : P.seqtraits) {
        bool had = false;
        for (const auto &x : T) had |= x.channel == t.channel && x.octave == t.octave;
        if (!had) T.push_back({t.channel, t.octave});
    }
    const size_t K = T.size();
    if (!K || K > 12) {
        puts("no worth terms, or more than 12");
        return 1;
    }
    double today = 0, err0 = 0, hour = 0;
    { // today's gate and stages, as they are
        if (P.phasecost.empty()) gg.set(P.gate, P.scheme, P.phasesum, P.phasesum_limit, P.phasesum_sq ? 2 : 0);
        else gg.set(P.gate, P.scheme, P.phasecost_sums(), P.phasecost_limit, 1);
        Profile Q = P;
        SeqScreen S;
        WorldWorth ww;
        if (Q.seq_keep <= 0 || !S.init(Q) || !ww.init(Q, nullptr, 1) || !S.calibrate(Q, gg, ww, BLOCK, 8)) {
            puts("today's stages do not start");
            return 1;
        }
        SeqScreen V;
        Profile J = P;
        J.joint_keep = .5;
        J.seq_keep = std::max(.01, P.seq_keep);
        J.seq_keep2 = 0;
        WorldWorth none;
        if (!V.init(J) || !V.calibrate(J, gg, none, BLOCK, 6) || !V.joint_on) {
            puts("no joint worth for this profile");
            return 1;
        }
        printf("%s\n", V.joint_text.c_str());
        std::vector<uint64_t> all, i0;
        std::vector<float> s0, v;
        uint64_t gated = 0, at = BASE;
        const auto t0 = Clock::now();
        while (secs(t0) < len) {
            while (i0.size() < 8192 && secs(t0) < len) {
                if (!S.feed(gg, at, BLOCK, i0, s0, gated)) return 1;
                at += BLOCK;
            }
            if ((!S.level2.empty() || S.joint_on) && !S.refine(i0, s0)) return 1;
            if (Q.first_sub > 0 && !i0.empty()) {
                ww.first(i0, v, float(Q.worth_tilt), Q.first_sub, Q.first_terms);
                S.add_traits(i0, v);
                size_t q = 0;
                for (size_t i = 0; i < i0.size(); i++)
                    if (v[i] >= Q.first_min) i0[q++] = i0[i];
                i0.resize(q);
            }
            if (Q.worth_keep > 0 && !i0.empty()) {
                ww.worth(i0, v, float(Q.worth_tilt), Q.worth_sub);
                S.add_traits(i0, v);
                size_t q = 0;
                for (size_t i = 0; i < i0.size(); i++)
                    if (v[i] >= Q.worth_min) i0[q++] = i0[i];
                i0.resize(q);
            }
            all.insert(all.end(), i0.begin(), i0.end());
            i0.clear();
            s0.clear();
        }
        hour = secs(t0);
        const double n = double(all.size());
        if (all.empty() || !V.joint(all, v)) return 1;
        double q = 0;
        for (float x : v) {
            const double y = std::exp(b * x);
            today += y;
            q += y * y;
        }
        err0 = q / (today * today);
        printf("today: %.3g seeds, %.3g gated, %.0f worlds; %.3g s in the screens, %.3g s behind them; b %.2f\n",
               double(at - BASE), double(gated), n, hour, n * scan, b);
        hour += n * scan;
        fflush(stdout);
    }
    // any seeds' phases
    const size_t M = 600000;
    std::vector<float> bg(M * K);
    for (size_t j = 0; j < M; j++) phases_of(P, T, uint64_t(seed_of(P.scheme, BASE * 3 + j)), &bg[j * K]);
    Profile J = P;
    J.joint_keep = .5;
    J.seq_keep2 = 0;
    J.first_sub = 0;
    std::vector<char> use(K, 1);
    Sample A;
    {
        puts("no gate:");
        J.gate.layers.clear();
        J.phasesum.clear();
        J.phasecost.clear();
        J.seq_keep = 2e-5;
        SeqScreen S;
        if (!take(J, gg, S, T, len, 400000, A)) {
            puts("no sample");
            return 1;
        }
        printf("  %.3g seeds, %zu worlds, %.2f ns a seed, %.2f us a joint worth\n", double(A.seeds), A.idx.size(),
               1e9 * A.time / double(A.seeds), 1e6 * A.joint);
    }
    auto weigh = [&](const Sample &X, std::vector<double> &v) {
        float top = -1e30f;
        for (float x : X.w) top = std::max(top, x);
        v.resize(X.w.size());
        for (size_t i = 0; i < v.size(); i++) v[i] = X.n[i] * std::exp(b * (X.w[i] - top));
    };
    auto show = [&] {
        for (const auto &t : T) printf("  %s %d: %.2f +- %.2f\n", CHANNEL_NAMES[t.channel], t.octave, t.w, t.se);
        fflush(stdout);
    };
    auto prune = [&](const Sample &X, const std::vector<double> &v, const std::vector<float> &g) {
        fit(T, X.t, v, g, use);
        show();
        bool less = false;
        for (size_t k = 0; k < K; k++)
            if (use[k] && (std::fabs(T[k].w) < .12 || std::fabs(T[k].w) < 2 * T[k].se)) {
                use[k] = 0;
                T[k].w = 0;
                less = true;
            }
        if (less) {
            fit(T, X.t, v, g, use);
            show();
        }
    };
    std::vector<double> v;
    weigh(A, v);
    prune(A, v, bg);
    // a loose limit, where 97% of the weight stays, and the sample within it
    auto limit_at = [&](const Sample &X, const std::vector<double> &v, double share) {
        std::vector<std::pair<double, double>> c;
        double all = 0;
        for (size_t i = 0; i < v.size(); i++) {
            c.push_back({cost_of(T, &X.t[i * K]), v[i]});
            all += v[i];
        }
        std::sort(c.begin(), c.end());
        double s = 0;
        for (auto &x : c) {
            s += x.second;
            if (s >= share * all) return x.first;
        }
        return c.back().first;
    };
    const std::vector<Term> T1 = T;
    const double L1 = limit_at(A, v, .97);
    set_gate(J, T, L1);
    size_t in = 0;
    for (size_t j = 0; j < M; j++) in += cost_of(T, &bg[j * K]) <= L1;
    const double p1 = double(in) / double(M);
    J.seq_keep = .01;
    printf("within a cost of %.2f (%.3g of the seeds; 97%% of the weight):\n", L1, p1);
    Sample B;
    SeqScreen S;
    if (!take(J, gg, S, T, len, 6000000, B, 16)) {
        puts("no sample");
        return 1;
    }
    printf("  %.3g seeds, %.3g gated, %zu worlds, %.2f us a joint worth\n", double(B.seeds), double(B.gated), B.idx.size(),
           1e6 * B.joint);
    std::vector<float> bg1;
    for (size_t j = 0; j < M; j++)
        if (cost_of(T1, &bg[j * K]) <= L1) bg1.insert(bg1.end(), &bg[j * K], &bg[j * K] + K);
    weigh(B, v);
    std::fill(use.begin(), use.end(), 1);
    if (bg1.size() / K >= 5000) prune(B, v, bg1);
    // limits: the gate as it runs, then the best shares
    const size_t n = B.idx.size();
    std::vector<double> c(n);
    for (size_t i = 0; i < n; i++) c[i] = cost_of(T, &B.t[i * K]);
    double tg = 0;
    std::vector<uint32_t> o(n);
    for (size_t i = 0; i < n; i++) o[i] = uint32_t(i);
    std::sort(o.begin(), o.end(), [&](uint32_t x, uint32_t y) { return B.sum[x] > B.sum[y]; });
    float top = -1e30f;
    for (float x : B.w) top = std::max(top, x);
    auto gate_time = [&](const Profile &G, double &share) {
        gg.set(G.gate, G.scheme, G.phasecost_sums(), G.phasecost_limit, 1);
        uint64_t found = 0, at = BASE;
        const auto t0 = Clock::now();
        while (secs(t0) < .7) {
            for (uint64_t a = 0; a < BLOCK * 4; a += BLOCK) {
                uint32_t f = 0;
                if (!gg.g.run_card(at + a, BLOCK, f)) return -1.;
                found += f;
            }
            at += BLOCK * 4;
        }
        share = double(found) / double(at - BASE);
        return secs(t0) / double(at - BASE);
    };
    {
        double s;
        Profile G = J;
        set_gate(G, T1, L1);
        const double g = gate_time(G, s);
        tg = std::max(1e-10, (B.time - g * double(B.seeds)) / double(B.gated));
        printf("%.1f ns a gated world for the sequences\n", 1e9 * tg);
    }
    // the exact worth of the lead octave of both stacks (every second row and column) as a stage of its own between the
    // sequences and the joint worth
    std::vector<float> e;
    double te = 0;
    if (S.init_exact(J, .15, 2) && S.exact.size() == 2) {
        e = B.sum;
        std::vector<float> d;
        const auto t0 = Clock::now();
        for (int q = 0; q < 2; q++) {
            if (!S.seq->worth(q, B.idx, d, 2)) return 1;
            for (size_t i = 0; i < n; i++) e[i] += d[i];
        }
        te = .75 * secs(t0) / double(n);
        printf("exact %s and %s: %.2f us a world for both\n", S.name(S.exact[0]).c_str(), S.name(S.exact[1]).c_str(),
               1e6 * te / .75);
    }
    double last = 0;
    for (const double keep : {.95, .85, .75, .65, .55, .45, .35, .25, .16, .1}) {
        const double L = limit_at(B, v, keep);
        if (std::fabs(L - last) < 1e-6) continue;
        last = L;
        Profile G = J;
        set_gate(G, T, L);
        double share = 0;
        const double g = gate_time(G, share);
        if (g < 0) {
            printf("cost %.2f: too much for the gate's list\n", L);
            continue;
        }
        const double gated = share * double(B.seeds);
        constexpr int Q = 800;
        const double step = .02;
        std::vector<uint32_t> r;
        double inside = 0;
        for (const uint32_t i : o)
            if (c[i] <= L) {
                r.push_back(i);
                inside += B.n[i];
            }
        if (r.size() < 400) break;
        struct Plan {
            double best = 0, share = 0, share2 = 0, share3 = 0, gain = 0, err = 0, time = 0, worlds = 0, part[4] = {};
        } two[2];
        std::vector<double> gain(Q), num(Q);
        for (int design = 0; design < (e.empty() ? 1 : 2); design++) {
            Plan &p = two[design];
            float at = 0, at2 = -1e30f;
            int bb = 0;
            for (double f = 1; f * inside > 200; f *= design ? .631 : .7943) {
                size_t first = 0;
                double many = 0;
                while (first < r.size() && many < f * inside) many += B.n[r[first++]];
                std::vector<std::pair<float, float>> q;
                if (design) {
                    q.resize(first);
                    for (size_t k = 0; k < first; k++) q[k] = {-e[r[k]], B.n[r[k]]};
                    std::sort(q.begin(), q.end());
                }
                for (const double f2 : {1., .5, .35, .25, .18, .12, .08, .05, .03}) {
                    if ((design == 0) != (f2 == 1.)) continue;
                    float cut = -1e30f;
                    double pass = many;
                    if (design) {
                        pass = 0;
                        size_t k = 0;
                        while (k < q.size() && pass < f2 * many) pass += q[k++].second;
                        cut = -q[k - 1].first;
                        if (k < 200) break;
                    }
                    std::fill(gain.begin(), gain.end(), 0.);
                    std::fill(num.begin(), num.end(), 0.);
                    for (size_t k = 0; k < first; k++) {
                        const uint32_t i = r[k];
                        if ((i & 1) || (design && e[i] < cut)) continue;
                        const int z = std::min(Q - 1, int(double(top - B.w[i]) / step));
                        gain[z] += v[i];
                        num[z] += B.n[i];
                    }
                    double A1 = 0, C = 0;
                    for (int z = 0; z < Q; z++) {
                        A1 += gain[z];
                        C += num[z];
                        if (C < 40) continue;
                        const double y =
                            A1 / (.5 * (double(B.seeds) * g + gated * tg + (design ? many * te : 0) + pass * B.joint) + C * scan);
                        if (y > p.best) {
                            p.best = y;
                            at = B.sum[r[first - 1]];
                            at2 = cut;
                            bb = z + 1;
                        }
                    }
                }
            }
            double A1 = 0, C = 0, both = 0, sq = 0, first = 0, mid = 0;
            for (const uint32_t i : r) {
                if (B.sum[i] < at) break;
                first += B.n[i];
                if (design && e[i] < at2) continue;
                mid += B.n[i];
                if (double(top - B.w[i]) >= step * bb) continue;
                both += B.n[i];
                if (i & 1) {
                    A1 += v[i];
                    sq += v[i] * v[i];
                    C += B.n[i];
                }
            }
            p.time = .5 * (double(B.seeds) * g + gated * tg + (design ? first * te : 0) + mid * B.joint) + C * scan;
            p.gain = A1;
            p.err = sq / (A1 * A1);
            p.worlds = both;
            p.share = first / gated;
            p.share2 = mid / first;
            p.share3 = both / mid;
            p.part[0] = 50 * double(B.seeds) * g / p.time;
            p.part[1] = 50 * gated * tg / p.time;
            p.part[2] = design ? 50 * first * te / p.time : 0;
            p.part[3] = 50 * mid * B.joint / p.time;
        }
        printf("cost %.3f (%.2f of the weight, %.3g of the seeds), gate %.0f ps a seed\n", L, keep, share, 1e12 * g);
        for (int design = 0; design < (e.empty() ? 1 : 2); design++) {
            const Plan &p = two[design];
            char q[64];
            if (design) snprintf(q, sizeof q, "seq=%.4g:%.3g seqevery=2 seqexact=2", p.share, p.share2);
            else snprintf(q, sizeof q, "seq=%.4g", p.share);
            printf(
                "    %s joint=%.4g: %.0f worlds, time: gate %.0f%%, sequences %.0f%%, exact %.0f%%, joint %.0f%%; x%.2f (+-%.0f%%) of today's finds an hour\n",
                q, p.share3, p.worlds, p.part[0], p.part[1], p.part[2], p.part[3],
                p.gain * std::exp(b * double(top)) / p.time / (today / hour), 100 * std::sqrt(p.err + err0));
        }
        std::string w;
        for (const auto &l : G.gate.layers) {
            char x[96];
            snprintf(x, sizeof x, "gate %s %d %s %.4f / ", CHANNEL_NAMES[l.channel], l.octave, l.centre == .5 ? "0.5" : "0",
                     l.half);
            w += x;
        }
        printf("    %s%s\n", w.c_str(), line_of(T, L).c_str());
        fflush(stdout);
    }
    return 0;
}
