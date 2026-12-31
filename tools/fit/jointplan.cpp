// tools/fit/jointplan.cpp: the phase windows' width and the shares of a whole-world profile's `seq` and `joint` lines
// that give the most finds an hour, reckoned from worlds that really pass its gate.
// usage: jointplan PROFILE SCANMS [loose=.03] [n=3000000] [wide=.7,1,1.4,2] [KEY=VALUE ...]     SCANMS: what one world
// costs behind the screens (tables, scan, looks, floods), in ms of the card Finds are taken to go as exp(b W) with a
// world's joint worth W, for a few b. Half of the worlds choose the shares, the other half say what they give. Today's
// stages (the profile's seq, exact octaves, first cut, tables; or its seq and joint) are run as they are, timed, and
// their worlds valued the same way. wide: every phase window and the phase sum so many times as wide (the option
// gatewide).
// +-: the standard error of the ratio from the worlds it rests on (exp(b W) of few worlds is mostly noise); over about
// 25% use a smaller loose= so that more of the worlds count, and more n=.
// The second table of a width has the exact worth of each stack's lead octave, on every second row and column, between
// the two (seq A B every=2 exact=2).
#include "gpu/seqscreen.hpp"
#include "gpu/cudatables.h"
#include <chrono>
#include <cstdio>
using namespace octavian;
using Clock = std::chrono::steady_clock;
static double secs(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
constexpr double BS[4] = {.6, .8, 1., 1.3};
constexpr uint64_t BLOCK = 1ull << 26, BASE = 1ull << 40;
int main(int argc, char **argv) {
    if (argc < 3) {
        puts("jointplan PROFILE SCANMS [loose=.03] [n=3000000] [wide=.7,1,1.4,2] [KEY=VALUE ...]");
        return 2;
    }
    Profile P = Profile::load(argv[1]);
    const double scan = 1e-3 * std::atof(argv[2]);
    double loose = .03;
    size_t want = 3000000;
    std::vector<std::string> wides{"0.7", "1", "1.4", "2"};
    for (int i = 3; i < argc; i++) {
        const std::string a = argv[i];
        if (a.rfind("loose=", 0) == 0) loose = std::stod(a.substr(6));
        else if (a.rfind("n=", 0) == 0) want = size_t(std::stod(a.substr(2)));
        else if (a.rfind("wide=", 0) == 0) {
            wides.clear();
            std::istringstream in(a.substr(5));
            std::string x;
            while (std::getline(in, x, ',')) wides.push_back(x);
        } else if (!P.set(argv[i])) {
            fprintf(stderr, "unknown %s\n", argv[i]);
            return 2;
        }
    }
    GpuGate gg;
    gg.init("", 1u << 23);
    double today[4] = {}, err0[4] = {}, hour = 0;
    bool told = false;
    { // today's stages
        gg.set(P.gate, P.scheme, P.phasesum, P.phasesum_limit, P.phasesum_sq ? 2 : 0);
        Profile Q = P;
        SeqScreen T;
        WorldWorth ww;
        if (Q.seq_keep <= 0 || !T.init(Q) || !ww.init(Q, nullptr, 1) || !T.calibrate(Q, gg, ww, BLOCK, 6)) {
            puts("today's stages do not start");
            return 1;
        }
        SeqScreen V;
        Profile J = P;
        J.joint_keep = .5;
        J.seq_keep = loose;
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
        while (secs(t0) < 20) {
            while (i0.size() < 8192 && secs(t0) < 20) {
                if (!T.feed(gg, at, BLOCK, i0, s0, gated)) return 1;
                at += BLOCK;
            }
            if ((!T.level2.empty() || T.joint_on) && !T.refine(i0, s0)) return 1;
            if (Q.first_sub > 0 && !i0.empty()) {
                ww.first(i0, v, float(Q.worth_tilt), Q.first_sub, Q.first_terms);
                T.add_traits(i0, v);
                size_t q = 0;
                for (size_t i = 0; i < i0.size(); i++)
                    if (v[i] >= Q.first_min) i0[q++] = i0[i];
                i0.resize(q);
            }
            if (Q.worth_keep > 0 && !i0.empty()) {
                ww.worth(i0, v, float(Q.worth_tilt), Q.worth_sub);
                T.add_traits(i0, v);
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
        for (int k = 0; k < 4; k++) {
            double q = 0;
            for (float x : v) {
                const double y = std::exp(BS[k] * x);
                today[k] += y;
                q += y * y;
            }
            err0[k] = q / (today[k] * today[k]);
        }
        hour += n * scan;
        told = true;
        printf(
            "today: %.3g seeds, %.3g gated, %.0f worlds in %.1f s: %.0f%% of the time in the screens at %.3g ms a world behind them\n",
            double(at - BASE), double(gated), n, hour - n * scan, 100 * (1 - n * scan / hour), 1e3 * scan);
        fflush(stdout);
    }
    for (const auto &wide : wides) {
        Profile J = P;
        J.joint_keep = .5;
        J.seq_keep = loose;
        J.seq_keep2 = 0;
        J.set("gatewide=" + wide);
        gg.set(J.gate, J.scheme, J.phasesum, J.phasesum_limit, J.phasesum_sq ? 2 : 0);
        SeqScreen S;
        WorldWorth none;
        if (!S.init(J) || !S.calibrate(J, gg, none, BLOCK, 6) || !S.joint_on) {
            printf("windows x%s: do not start\n", wide.c_str());
            continue;
        }
        // the loose worlds: the sequences' sum and the joint worth of each
        std::vector<uint64_t> idx;
        std::vector<float> sum, w;
        uint64_t gated = 0, at = BASE;
        auto t0 = Clock::now();
        while (idx.size() < want && secs(t0) < 25) {
            if (!S.feed(gg, at, BLOCK, idx, sum, gated)) return 1;
            at += BLOCK;
        }
        const double tg = secs(t0) / double(gated);
        if (idx.size() > want * 3 / 2) {
            gated = uint64_t(double(gated) * double(want) / double(idx.size()));
            idx.resize(want);
            sum.resize(want);
        }
        t0 = Clock::now();
        if (!S.joint(idx, w)) return 1;
        const double tj = secs(t0) / double(idx.size());
        const size_t n = idx.size();
        std::vector<uint32_t> o(n);
        for (size_t i = 0; i < n; i++) o[i] = uint32_t(i);
        std::sort(o.begin(), o.end(), [&](uint32_t a, uint32_t b) { return sum[a] > sum[b]; });
        printf(
            "windows x%s: %.3g gated worlds, %zu by the sequences at %.3g; %.1f ns a gated world, %.2f us a world for the joint worth\n",
            wide.c_str(), double(gated), n, loose, 1e9 * tg, 1e6 * tj);
        // (bins of the joint worth, from the top down)
        float top = -1e30f;
        for (float x : w) top = std::max(top, x);
        constexpr int B = 800;
        const double step = .02;
        for (int k = 0; k < 4; k++) {
            double best = 0;
            size_t bf = n;
            int bb = 1;
            for (double f = 1; f * double(n) > 200; f *= .7943) {
                const size_t first = size_t(f * double(n));
                std::vector<double> g(B, 0.), c(B, 0.);
                for (size_t r = 0; r < first; r++) {
                    const uint32_t i = o[r];
                    if (i & 1) continue;
                    const int q = std::min(B - 1, int(double(top - w[i]) / step));
                    g[q] += std::exp(BS[k] * w[i]);
                    c[q]++;
                }
                double G = 0, C = 0;
                for (int q = 0; q < B; q++) {
                    G += g[q];
                    C += c[q];
                    if (C < 50) continue;
                    const double v = G / (.5 * (double(gated) * tg + double(first) * tj) + C * scan);
                    if (v > best) {
                        best = v;
                        bf = first;
                        bb = q + 1;
                    }
                }
            }
            double G = 0, C = 0, both = 0, Q = 0;
            for (size_t r = 0; r < bf; r++) {
                const uint32_t i = o[r];
                if (double(top - w[i]) >= step * bb) continue;
                both++;
                if (i & 1) {
                    const double y = std::exp(BS[k] * w[i]);
                    G += y;
                    Q += y * y;
                    C++;
                }
            }
            const double t = .5 * (double(gated) * tg + double(bf) * tj) + C * scan;
            printf("  b %.1f: seq=%.4g joint=%.4g gatewide=%s: %5.0f worlds, screens %.0f%% of the time", BS[k],
                   double(bf) / double(gated), both / double(bf), wide.c_str(), both, 100 * (1 - C * scan / t));
            if (told)
                printf("; x%.2f (+-%.0f%%) of today's finds an hour", G / t / (today[k] / hour),
                       100 * std::sqrt(Q / (G * G) + err0[k]));
            puts("");
        }
        // the same with the exact worth of the lead octave of each stack (every second row and column) between the
        // sequences and the joint worth: seq=A:B, seqevery=2, seqexact=2 (the second octave only for half of them)
        SeqScreen &X = S;
        if (!X.init_exact(J, .15, 2) || X.exact.size() < 2) {
            puts("  no two octaves for an exact look");
            continue;
        }
        std::vector<float> e = sum, d;
        t0 = Clock::now();
        for (int s = 0; s < 2; s++) {
            if (!X.seq->worth(s, idx, d, 2)) return 1;
            for (size_t i = 0; i < n; i++) e[i] += d[i];
        }
        const double te = .75 * secs(t0) / double(n);
        printf("  exact %s and %s: %.2f us a world for both\n", X.name(X.exact[0]).c_str(), X.name(X.exact[1]).c_str(),
               1e6 * te / .75);
        for (int k = 0; k < 4; k++) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; i++) v[i] = float(std::exp(BS[k] * (w[i] - top)));
            double best = 0;
            size_t bf = n;
            float be = -1e30f;
            int bb = 1;
            double bs = 1;
            for (double f = 1; f * double(n) > 200; f *= .7079) {
                const size_t first = size_t(f * double(n));
                std::vector<float> t(first);
                for (size_t r = 0; r < first; r++) t[r] = e[o[r]];
                for (const double f2 : {.5, .35, .25, .18, .12, .08, .05, .03}) {
                    const size_t m = size_t(f2 * double(first));
                    if (m < 200) break;
                    std::nth_element(t.begin(), t.begin() + long(m), t.end(), std::greater<float>());
                    const float cut = t[m];
                    std::vector<double> g(B, 0.), c(B, 0.);
                    for (size_t r = 0; r < first; r++) {
                        const uint32_t i = o[r];
                        if ((i & 1) || e[i] < cut) continue;
                        const int q = std::min(B - 1, int(double(top - w[i]) / step));
                        g[q] += v[i];
                        c[q]++;
                    }
                    double G = 0, C = 0;
                    for (int q = 0; q < B; q++) {
                        G += g[q];
                        C += c[q];
                        if (C < 50) continue;
                        const double y = G / (.5 * (double(gated) * tg + double(first) * te + double(m) * tj) + C * scan);
                        if (y > best) {
                            best = y;
                            bf = first;
                            be = cut;
                            bb = q + 1;
                            bs = f2;
                        }
                    }
                }
            }
            double G = 0, C = 0, both = 0, mid = 0, Q = 0;
            for (size_t r = 0; r < bf; r++) {
                const uint32_t i = o[r];
                if (e[i] < be) continue;
                mid++;
                if (double(top - w[i]) >= step * bb) continue;
                both++;
                if (i & 1) {
                    const double y = std::exp(BS[k] * w[i]);
                    G += y;
                    Q += y * y;
                    C++;
                }
            }
            const double t = .5 * (double(gated) * tg + double(bf) * te + mid * tj) + C * scan;
            printf(
                "  b %.1f: seq=%.4g:%.3g seqevery=2 seqexact=2 joint=%.4g gatewide=%s: %5.0f worlds, screens %.0f%% of the time; x%.2f (+-%.0f%%) of today's finds an hour\n",
                BS[k], double(bf) / double(gated), bs, both / mid, wide.c_str(), both, 100 * (1 - C * scan / t),
                G / t / (today[k] / hour), 100 * std::sqrt(Q / (G * G) + err0[k]));
        }
        fflush(stdout);
    }
    return 0;
}
