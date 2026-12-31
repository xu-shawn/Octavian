// tools/bench/seqbench.cpp: the gradient-sequence screen on the card against the CPU's numbers, and its speed.
// usage: seqbench PROFILE [KEY=VALUE ...]      (the profile's worth line gives the tilt; seq=KEEP:KEEP2)
#include "gpu/seqscreen.hpp"
#include "gpu/cudatables.h"
#include <chrono>
#include <cstdio>
using namespace octavian;
using Clock = std::chrono::steady_clock;
static double corr(const std::vector<float> &a, const std::vector<float> &b) {
    double x = 0, y = 0, xx = 0, yy = 0, xy = 0;
    const double n = double(a.size());
    for (size_t i = 0; i < a.size(); i++) {
        x += a[i];
        y += b[i];
        xx += double(a[i]) * a[i];
        yy += double(b[i]) * b[i];
        xy += double(a[i]) * b[i];
    }
    return (xy - x * y / n) / std::sqrt((xx - x * x / n) * (yy - y * y / n));
}
static double sd(const std::vector<float> &a) {
    double x = 0, xx = 0;
    for (float v : a) {
        x += v;
        xx += double(v) * v;
    }
    x /= a.size();
    return std::sqrt(xx / a.size() - x * x);
}
int main(int argc, char **argv) {
    Profile P = Profile::load(argv[1]);
    for (int i = 2; i < argc; i++)
        if (!P.set(argv[i])) {
            fprintf(stderr, "unknown %s\n", argv[i]);
            return 2;
        }
    if (P.seq_keep <= 0) P.seq_keep = 1e-3;
    GpuGate gg;
    gg.init("", 1u << 23);
    gg.set(P.gate, P.scheme, P.phasesum, P.phasesum_limit, P.phasesum_sq ? 2 : 0);
    SeqScreen S;
    if (!S.init(P) || !S.init_exact(P, 0, 8)) {
        puts("no room on the card");
        return 1;
    }
    puts(S.text.c_str());
    auto secs = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
    // against the CPU: 200 worlds
    std::vector<uint64_t> idx;
    for (uint64_t k = 0; k < 200; k++) idx.push_back(k);
    std::vector<float> d, t;
    Sampler s;
    const int64_t period = period_of(P.coarse);
    for (size_t e = 0; e < S.exact.size(); e++) {
        S.seq->worth(int(e), idx, d);
        const int st = S.exact[e];
        const auto &T = S.oct[st];
        const OctavePlan plan(CONFIGS[P.world][T.channel]);
        const int j = plan.index_of(T.octave);
        const double sig = T.worth[0].second;
        const SeqShape sh = seq_shape(T.worth[0].second);
        double worst = 0, rms = 0;
        std::vector<float> ex, q;
        for (size_t i = 0; i < idx.size(); i++) {
            s.reset(seed_of(P.scheme, idx[i]), P.world);
            const Perlin &o = s.get(T.channel).octave[T.side][j];
            t.assign(65536, 0.f);
            add_blurred_octave(o, T.worth[0].first, 1, sig, 256, t);
            double a = 0;
            for (float v : t) a += std::exp(double(v));
            const double exact = std::log(a / 65536), h = seq_half_variance(o, T.worth[0].first, sh);
            ex.push_back(float(exact));
            q.push_back(float(h));
            const double off = d[i] - (exact - h);
            worst = std::max(worst, std::fabs(off));
            rms += off * off;
        }
        printf(
            "%s blur %.2f cells: exact worth sd %.3f, sequence value sd %.3f, correlation %.3f; card against CPU: rms %.4f, worst %.4f\n",
            S.name(st).c_str(), sig, sd(ex), sd(q), corr(ex, q), std::sqrt(rms / idx.size()), worst);
    }
    { // the whole sum (worth forms and traits) and the traits alone against the CPU
        std::vector<float> all, tr(idx.size(), 0.f);
        S.seq->total(idx, all);
        if (S.extra) S.extra->total(idx, tr);
        double w1 = 0, w2 = 0;
        for (size_t i = 0; i < idx.size(); i++) {
            s.reset(seed_of(P.scheme, idx[i]), P.world);
            double a = 0, b = 0;
            for (const auto &o : S.oct) {
                const OctavePlan plan(CONFIGS[P.world][o.channel]);
                const Perlin &p = s.get(o.channel).octave[o.side][plan.index_of(o.octave)];
                for (auto &x : o.worth)
                    for (auto &y : o.worth) a += x.first * y.first * seq_half_variance(p, 1, seq_shape(x.second, y.second));
                for (auto &x : o.traits) b += x.first * seq_half_variance(p, 1, seq_shape(x.second));
            }
            w1 = std::max(w1, std::fabs(a + b - all[i]));
            w2 = std::max(w2, std::fabs(b - tr[i]));
        }
        printf("sum of all steps, card against CPU: worst %.4f; the traits' part: worst %.4f\n", w1, w2);
    }
    // speed, and worth() of what passes
    std::vector<uint64_t> out;
    std::vector<float> sum;
    uint64_t gated = 0, base = 0;
    auto t0 = Clock::now();
    while (secs(t0) < 6 && out.size() < (1u << 17)) {
        S.feed(gg, base, 1ull << 26, out, sum, gated);
        base += 1ull << 26;
    }
    double sec = secs(t0);
    printf("gate and sequences: %.3g seeds, %.3g gated, %zu pass (%.3g) in %.2f s: %.2f ns a gated world\n", double(base),
           double(gated), out.size(), double(out.size()) / gated, sec, 1e9 * sec / gated);
    if (out.size() > (1u << 16)) {
        out.resize(1u << 16);
        sum.resize(out.size());
    }
    for (size_t e = 0; e < S.exact.size(); e++) {
        t0 = Clock::now();
        S.seq->worth(int(e), out, d);
        sec = secs(t0);
        printf("exact %s: %.3f us a world", S.name(S.exact[e]).c_str(), 1e6 * sec / out.size());
        std::vector<float> d1;
        for (int k = 2; k < 5; k += 2) {
            t0 = Clock::now();
            S.seq->worth(int(e), out, d1, k);
            sec = secs(t0);
            printf("; every %d: %.3f us, correlation %.4f", k, 1e6 * sec / out.size(), corr(d, d1));
        }
        puts("");
    }
    WorldWorth ct;
    const int sub = std::max(1, P.worth_sub);
    if (!ct.init(P, nullptr, 1)) {
        puts("no room for the tables");
        return 1;
    }
    std::vector<uint64_t> some(out.begin(), out.begin() + std::min<size_t>(out.size(), 8192));
    std::vector<float> W, q(sum.begin(), sum.begin() + some.size());
    t0 = Clock::now();
    ct.worth(some, W, float(P.worth_tilt), sub);
    sec = secs(t0);
    printf("worth by the tables: %.2f us a world; sd %.3f among those that passed; correlation with the sequences' sum %.3f",
           1e6 * sec / some.size(), sd(W), corr(W, q));
    for (size_t e = 0; e < S.exact.size(); e++) {
        S.seq->worth(int(e), some, d);
        for (size_t i = 0; i < q.size(); i++) q[i] += d[i];
        printf(", with %s exact %.3f", S.name(S.exact[e]).c_str(), corr(W, q));
    }
    puts("");
    // the worth on the card against the CPU's rule
    {
        Sampler c;
        std::vector<float> t;
        double worst = 0;
        const size_t n = std::min<size_t>(12, some.size());
        for (size_t i = 0; i < n; i++) {
            c.reset(uint64_t(seed_of(P.scheme, some[i])), P.world);
            const double v = world_worth(c, P, period_of(P.coarse), t);
            worst = std::max(worst, std::fabs(v - double(W[i])));
            if (i < 3) printf("worth of world %zu: card %.4f, CPU %.4f\n", i, W[i], v);
        }
        printf("worth, card against CPU over %zu worlds: worst %.4f\n", n, worst);
    }
    // the joint worth from the cells that carry it: against the finest tables, for the leads, points a cell and bars there are
    {
        const std::vector<uint64_t> few(some.begin(), some.begin() + std::min<size_t>(some.size(), 2048));
        std::vector<float> R, V, N;
        Profile P1 = P;
        P1.worth_sub = 1;
        WorldWorth fine;
        if (!fine.init(P1, nullptr, 1)) {
            puts("no room for the finest tables");
            return 1;
        }
        t0 = Clock::now();
        fine.worth(few, R, float(P.worth_tilt), 1);
        sec = secs(t0);
        const std::vector<float> W0(W.begin(), W.begin() + few.size());
        auto against = [&](const std::vector<float> &v) {
            double m = 0;
            std::vector<float> e;
            for (size_t i = 0; i < v.size(); i++) {
                e.push_back(v[i] - R[i]);
                m += e.back();
            }
            std::vector<float> a = R, b = v;
            const size_t k = v.size() / 10;
            std::nth_element(a.begin(), a.end() - k, a.end());
            std::nth_element(b.begin(), b.end() - k, b.end());
            const float qa = *(a.end() - k), qb = *(b.end() - k);
            int both = 0;
            for (size_t i = 0; i < v.size(); i++) both += R[i] >= qa && v[i] >= qb;
            printf("correlation %.4f, less %+.3f, sd of the difference %.3f, %.2f of the best tenth", corr(v, R), m / v.size(),
                   sd(e), double(both) / k);
        };
        printf("finest tables: %.1f us a world, sd %.3f; the profile's: ", 1e6 * sec / few.size(), sd(R));
        against(W0);
        puts("");
        auto joint = [&](const std::vector<uint64_t> &x, std::vector<float> &v, std::vector<float> &c) {
            std::vector<float> h, b, l;
            if (!S.seq->joint(0, x, v, h, &c) || !S.seq->joint(1, x, b, h, &l)) return false;
            for (size_t i = 0; i < v.size(); i++) {
                v[i] += b[i];
                c[i] = std::max(c[i], l[i]);
            }
            return true;
        };
        std::vector<SeqScreen::Octave> terms;
        const Profile P0 = P;
        if (!SeqScreen::joint_terms(P, 0, terms)) puts("joint: two blurs of one octave, or either sign");
        else {
            std::vector<std::string> leads{""};
            double most = 0;
            for (auto &o : terms) most = std::max(most, o.spread);
            for (auto &o : terms)
                if (o.spread > .3 * most) leads.push_back(std::string(1, CHANNEL_NAMES[o.channel][0]) + std::to_string(o.octave));
            for (const auto &l : leads)
                for (int side = l.empty() ? 0 : 1; side <= (l.empty() ? 0 : 4); side += std::max(1, side))
                    for (double bar : {0., 1.8, 2.1, 2.5}) {
                        if (l.empty() != (bar == 0)) continue;
                        P = P0;
                        P.joint_lead = l;
                        P.joint_side = side;
                        P.joint_bar = bar > 0 && side == 2 ? bar + .4 : bar;
                        if (!S.init_joint(P)) {
                            if (bar < 2) printf("lead %s side %d: not\n", l.c_str(), side);
                            fflush(stdout);
                            continue;
                        }
                        if (!joint(some, V, N)) {
                            puts("the card failed");
                            return 1;
                        }
                        t0 = Clock::now();
                        joint(some, V, N);
                        sec = secs(t0);
                        double listed = 0;
                        for (float x : N) listed += x;
                        printf("%s: %.2f us a world, %.0f cells, ", S.joint_text.c_str(), 1e6 * sec / some.size(),
                               listed / N.size());
                        V.resize(few.size());
                        against(V);
                        puts("");
                        if (l.empty()) {
                            printf("  card and CPU (whole tables):");
                            for (int i = 0; i < 5; i++)
                                printf(" %.3f %.3f;", V[i], SeqScreen::joint_on_cpu(P, uint64_t(seed_of(P.scheme, few[i])), 128));
                            puts("");
                        }
                        fflush(stdout);
                    }
            P = P0;
        }
    }
    // from the peaks alone against the tables (P must be read without peaks= for them: peaks= given as an option here)
    if (P.worth_bar1 > 0) {
        Profile Q = P;
        Q.worth_bar1 = 0;
        WorldWorth tb;
        if (!tb.init(Q, nullptr, 1)) {
            puts("no room");
            return 1;
        }
        std::vector<float> T, V;
        t0 = Clock::now();
        tb.worth(some, T, float(P.worth_tilt), sub);
        double s0 = secs(t0);
        printf("tables %.2f us a world\n", 1e6 * s0 / some.size());
        for (double b1 : {4.5, 5.5, 6.5, 7.5})
            for (double b2 : {11., 12.5, 14.}) {
                Q.worth_bar1 = b1;
                Q.worth_bar2 = b2;
                WorldWorth pk;
                pk.init(Q, nullptr, 1);
                pk.worth(some, V, 1, 1);
                t0 = Clock::now();
                pk.worth(some, V, 1, 1);
                s0 = secs(t0);
                double m = 0, mm = 0;
                for (size_t i = 0; i < V.size(); i++) {
                    const double x = T[i] - V[i];
                    m += x;
                    mm += x * x;
                }
                m /= V.size();
                printf("peaks %.1f:%.1f %.2f us a world; tables - peaks %.3f +- %.3f, sd of the tables' %.3f, correlation %.4f\n",
                       b1, b2, 1e6 * s0 / some.size(), m, std::sqrt(std::max(0., mm / V.size() - m * m)), sd(T), corr(T, V));
            }
        const std::vector<uint64_t> few(some.begin(), some.begin() + std::min<size_t>(150, some.size()));
        Q.worth_bar1 = 5.5;
        Q.worth_bar2 = 12.5;
        WorldWorth pk;
        pk.init(Q, nullptr, 1);
        pk.worth(few, V, 1, 1);
        t0 = Clock::now();
        for (int i = 0; i < 20; i++) pk.worth(few, V, 1, 1);
        printf("in batches of %zu: %.2f us a world\n", few.size(), 1e6 * secs(t0) / 20 / few.size());
    }
    S.exact.clear();
}
