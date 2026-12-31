// tools/fit/seqplan.cpp: which gate widths and which shares of the world screens (seq KEEP KEEP2, worth keep=) give the
// most finds a second, without scanning a place: every combination is judged by the worth exp(S) of the worlds it lets
// through (S = worth + traits, taken as ln of a world's finds) over the card's time for them and for scanning them.
// The environment variable BETA is the power of a world's exp(S) its finds go with (1).
// With worthfirst=~F:SUB:TERMS also the plans with a first cut of the worth by its first TERMS terms on tables SUB
// times coarser, of shares .1 .2 .4 (F itself is not used).
// With LAW=a (instead of BETA) a world is worth what the runs of many shares showed: finds a world go with the share of
// worlds chosen by the score as share^-a (.45 at .77 X, about .65 at X), so a world whose score only a share q of the
// seeds reaches counts q^-a. The first gate and share (name the widest and loosest first) measure how many seeds reach
// a score. With LAW also the best plan without any table worth is printed (`noworth`: gate and sequences alone, their
// worlds judged by the full score), for scans that cost no more than the tables do; such a profile keeps its worth line
// as `worth TILT -1e30` (the terms in the sequences, no table).
// usage: seqplan PROFILE SCAN_MS[,SCAN_MS..] WIDTHS KEEPS SECONDS [KEY=VALUE ...]      WIDTHS: gatewide factors, KEEPS:
// first shares, both a,b,c; SCAN_MS: what the engine then spends on a world
#include "gpu/seqscreen.hpp"
#include <chrono>
#include <cstdio>
using namespace octavian;
using Clock = std::chrono::steady_clock;
static std::vector<double> list(const char *q) {
    std::vector<double> v;
    while (*q) {
        char *e;
        v.push_back(strtod(q, &e));
        q = *e ? e + 1 : e;
    }
    return v;
}
int main(int argc, char **argv) {
    const std::vector<double> prices = list(argv[2]);
    const double law = getenv("LAW") ? atof(getenv("LAW")) : 0, secs = atof(argv[5]);
    const std::vector<double> F = list(argv[3]), K = list(argv[4]);
    auto since = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
    const double beta = getenv("BETA") ? atof(getenv("BETA")) : 1;
    std::unique_ptr<WorldWorth> ct;
    // (score, ln of the share of the seeds above it), from the best score down
    std::vector<std::pair<double, double>> tail;
    double tail_slope = 0;
    auto lnshare = [&](double w) {
        if (w >= tail[0].first) return tail[0].second - tail_slope * (w - tail[0].first);
        size_t lo = 0, hi = tail.size() - 1;
        while (hi - lo > 1) {
            const size_t m = (lo + hi) / 2;
            (tail[m].first >= w ? lo : hi) = m;
        }
        return tail[lo].second;
    };
    for (double f : F) {
        Profile P = Profile::load(argv[1]);
        for (int i = 6; i < argc; i++)
            if (!P.set(argv[i])) {
                fprintf(stderr, "unknown %s\n", argv[i]);
                return 2;
            }
        P.set("gatewide=" + std::to_string(f));
        GpuGate gg;
        gg.init("", 1u << 23);
        gg.set(P.gate, P.scheme, P.phasesum, P.phasesum_limit, P.phasesum_sq ? 2 : 0);
        if (!ct) {
            ct = std::make_unique<WorldWorth>();
            if (!ct->init(P, nullptr, 1)) {
                puts("no room for the tables");
                return 1;
            }
        }
        for (double k1 : K) {
            P.seq_keep = k1;
            SeqScreen S;
            if (!S.init(P) || !S.init_exact(P) || !S.relevel(P, gg, 1ull << 26, 3)) {
                puts("no room on the card");
                return 1;
            }
            std::vector<uint64_t> idx;
            std::vector<float> v, d, W;
            uint64_t gated = 0, base = 0;
            const uint64_t block = 1ull << 26;
            auto t0 = Clock::now();
            while (since(t0) < secs && idx.size() < (1u << 18)) {
                if (!S.feed(gg, base, block, idx, v, gated)) return 1;
                base += block;
            }
            const double c1 = since(t0) / idx.size();
            const size_t n = idx.size();
            if (n < 300) {
                printf("gate x%.3g keep %.2g: only %zu worlds in %.1f s\n", f, k1, n, secs);
                continue;
            }
            // (the later octaves are asked of fewer)
            t0 = Clock::now();
            for (size_t e = 0; e < S.exact.size(); e++) {
                S.seq->worth(int(e), idx, d);
                for (size_t i = 0; i < n; i++) v[i] += d[i];
            }
            const double c2 = since(t0) / n * .7;
            // the best 8192 by now and 8192 of the others for all of them
            std::vector<int> o(n);
            for (size_t i = 0; i < n; i++) o[i] = int(i);
            std::sort(o.begin(), o.end(), [&](int a, int b) { return v[a] > v[b]; });
            std::vector<uint64_t> some;
            std::vector<double> weight;
            std::vector<size_t> rank;
            const size_t top = std::min<size_t>(8192, n), rest = std::min<size_t>(8192, n - top);
            for (size_t i = 0; i < top; i++) {
                some.push_back(idx[o[i]]);
                weight.push_back(1);
                rank.push_back(i);
            }
            for (size_t i = 0; i < rest; i++) {
                const size_t r = top + (n - top) * i / rest;
                some.push_back(idx[o[r]]);
                weight.push_back(double(n - top) / rest);
                rank.push_back(r);
            }
            // (trait lines alone: no table to pay for)
            double c3 = 0;
            if (P.worth_tilt != 0) {
                t0 = Clock::now();
                ct->worth(some, W, float(P.worth_tilt), std::max(1, P.worth_sub));
                c3 = since(t0) / some.size();
            } else W.assign(some.size(), 0.f);
            S.add_traits(some, W);
            std::vector<float> V;
            double c4 = 0;
            if (P.first_sub > 0) {
                t0 = Clock::now();
                if (!ct->first(some, V, float(P.worth_tilt), P.first_sub, P.first_terms)) {
                    puts("the card's first cut does not take these terms or this step");
                    V.clear();
                }
                c4 = since(t0) / some.size();
                if (!V.empty()) S.add_traits(some, V);
            }
            std::vector<int> fo(V.size());
            for (size_t i = 0; i < fo.size(); i++) fo[i] = int(i);
            std::sort(fo.begin(), fo.end(), [&](int a, int b) { return V[a] > V[b]; });
            // cut 2: the first R by rank; the first cut: the best share F of these by V; cut 3: W >= t
            const double ref = 25;
            std::vector<int> w(some.size());
            for (size_t i = 0; i < w.size(); i++) w[i] = int(i);
            std::sort(w.begin(), w.end(), [&](int a, int b) { return W[a] > W[b]; });
            // (the ten best tell only the slope: their own ranks are luck)
            if (law > 0 && tail.empty()) {
                double c = 0;
                std::vector<std::pair<double, double>> all;
                for (int i : w) {
                    c += weight[i];
                    all.push_back({double(W[i]), std::log(c / double(base))});
                }
                const size_t a = std::min<size_t>(10, all.size() - 1), b = std::min<size_t>(300, all.size() - 1);
                tail_slope = (all[b].second - all[a].second) / std::max(1e-6, all[a].first - all[b].first);
                tail.assign(all.begin() + a, all.end());
            }
            for (double ms : prices)
                for (int bare = 0; bare < (law > 0 && P.worth_tilt != 0 ? 2 : 1); bare++) {
                    const double scan = ms * 1e-3;
                    double best = -1, bk2 = 0, bk3 = 0, bfirst = 0, blevel = -1e30, brate = 0, bmean = 0, bshare[4] = {};
                    for (double R = 200; R <= double(n) * 1.001; R *= 1.35)
                        for (double F : {1., .1, .2, .4}) {
                            if (F < 1 && (V.empty() || bare)) continue;
                            double value = 0, count = 0, sum = 0;
                            const double in = std::min(R, double(n));
                            int seen = 0;
                            const double fixed = c1 * n + c2 * n + (bare ? 0 : F < 1 ? c4 + F * c3 : c3) * in;
                            double sure = 0;
                            size_t left = 0;
                            if (bare)
                                for (int i : w) left += double(rank[i]) < in;
                            double level = -1e30;
                            if (F < 1) {
                                double c = 0;
                                for (int i : fo) {
                                    if (double(rank[i]) >= in) continue;
                                    c += weight[i];
                                    level = V[i];
                                    if (c >= F * in) break;
                                }
                            }
                            // (50 sampled worlds, not a weight of 50: one of the thinly sampled rest stands for a hundred)
                            for (int i : w) {
                                if (double(rank[i]) >= in || (F < 1 && V[i] < level)) continue;
                                count += weight[i];
                                sum += weight[i] * double(W[i]);
                                if (law > 0) sure += weight[i] * std::exp(-law * lnshare(double(W[i])));
                                if (++seen < 50 || (bare && size_t(seen) < left)) continue;
                                // the value of the worlds past the cut t from their mean excess m over it (an
                                // exponential tail: exp(beta t) / (1 - beta m)): a plain sum would hang on the best one
                                // or two worlds
                                const double m = sum / count - double(W[i]);
                                value = count * std::exp(beta * (double(W[i]) - ref)) / (1 - std::min(.8, beta * m));
                                if (law > 0) value = sure;
                                const double all = fixed + scan * count, rate = value / all;
                                if (rate > best) {
                                    best = rate;
                                    bk2 = in / n;
                                    bk3 = count / (F * in);
                                    bfirst = F;
                                    blevel = level;
                                    brate = count / all;
                                    bmean = std::log(value / count) / beta + ref;
                                    bshare[0] = c1 * n / all;
                                    bshare[1] = c2 * n / all;
                                    bshare[2] = (fixed - (c1 + c2) * n) / all;
                                    bshare[3] = scan * count / all;
                                }
                            }
                        }
                    printf(
                        "%sgate x%.3g (%.3g of the seeds) seq=%.2g:%.3g worthkeep=%.3g first=%.2g: ln value/s %.3f; %.0f worlds/s of mean worth %.2f; %.2f ns a gated world, %.1f us a worth; time: gate and sequences %.0f%%, exact octaves %.0f%%, worth %.0f%%, scan %.0f%%",
                        bare ? "noworth " : "", f, double(gated) / base, k1, bk2, bk3, bfirst,
                        std::log(best) + (law > 0 ? 0 : beta * ref), brate, bmean, 1e9 * c1 * n / gated, 1e6 * c3,
                        100 * bshare[0], 100 * bshare[1], 100 * bshare[2], 100 * bshare[3]);
                    // where the phases of the worlds that count lie: the share of the value within 1/2, 3/4, 0.9 of each window
                    {
                        double t3 = 0, c = 0;
                        const double want = bk3 * bfirst * bk2 * n;
                        for (int i : w) {
                            if (double(rank[i]) >= bk2 * n || (bfirst < 1 && V[i] < blevel)) continue;
                            c += weight[i];
                            t3 = W[i];
                            if (c >= want) break;
                        }
                        std::map<std::string, std::vector<std::pair<double, double>>> ph;
                        Sampler s;
                        for (size_t i = 0; i < some.size(); i++)
                            if (double(rank[i]) < bk2 * n && W[i] >= t3 && (bfirst >= 1 || V[i] >= blevel)) {
                                uint64_t lo, hi;
                                world_halves(seed_of(P.scheme, some[i]), lo, hi);
                                for (const auto &l : P.gate.layers)
                                    for (int side = 0; side < 2; side++) {
                                        Perlin p;
                                        p.init(octave_random(noise_roots(lo, hi, CONFIGS[P.world][l.channel]), side, l.octave), 1,
                                               1);
                                        double x = p.fy - l.centre;
                                        x -= std::round(x);
                                        ph[std::string(1, CHANNEL_NAMES[l.channel][0]) + std::to_string(l.octave) + ":" +
                                           std::to_string(l.half).substr(0, 5)]
                                            .push_back({std::fabs(x), weight[i] * std::exp(beta * (double(W[i]) - ref))});
                                    }
                            }
                        printf("; 50/90/97%% of the value within |phase|");
                        for (auto &q : ph) {
                            auto &z = q.second;
                            std::sort(z.begin(), z.end());
                            double sum = 0, a = 0;
                            for (auto &x : z) sum += x.second;
                            double at[3] = {};
                            int j = 0;
                            const double lv[3] = {.5, .9, .97};
                            for (auto &x : z) {
                                a += x.second;
                                while (j < 3 && a >= lv[j] * sum) at[j++] = x.first;
                            }
                            printf(" %s %.3f/%.3f/%.3f", q.first.c_str(), at[0], at[1], at[2]);
                        }
                    }
                    if (prices.size() > 1) printf(" ; price %.3g ms", ms);
                    puts("");
                    fflush(stdout);
                }
        }
    }
    (void)ct.release(); // (the card is left to the exit)
}
