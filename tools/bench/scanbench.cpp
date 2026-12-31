// tools/bench/scanbench.cpp: how long the card's whole-world scan takes a seed (period tables, the places, the best a
// bucket with their fine scores: CudaTables::quick_batch) and, for a profile with an amplitude screen, the screen. Two
// builds are compared on one card:
// the sites' hash (in no order; positions, and scores to 1e-3) says whether they keep the same places.
// usage: scanbench PROFILE [SEEDS=64] [REPEATS=5] [FIRST=3000000 [KEY=VALUE ...]]     OCTAVIAN_SCAN_PROFILE=1: the
// kernels' own times too
#include "gpu/cudaflood.h"
#include "gpu/cudatables.h"
#include "gpu/views.hpp"
#include "gpu/floodrule.hpp"
#include "profile.hpp"
#include "tables.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
using namespace octavian;
using Clock = std::chrono::steady_clock;
int main(int argc, char **argv) {
    if (argc < 2) {
        printf("usage: scanbench PROFILE [SEEDS] [REPEATS] [FIRST]\n");
        return 2;
    }
    Profile P = Profile::load(argv[1]);
    for (int i = 5; i < argc; i++)
        if (!P.set(argv[i])) {
            printf("unknown override %s\n", argv[i]);
            return 2;
        }
    const int nseeds = argc > 2 ? atoi(argv[2]) : 64, reps = argc > 3 ? atoi(argv[3]) : 5;
    const uint64_t first = argc > 4 ? std::stoull(argv[4]) : 3000000;
    // the lean scan: time, how much is left, and the card's costs against the CPU's at the best places
    if (!P.views.empty() && P.lean1 > 0) {
        std::vector<CudaTerm> vt;
        std::vector<CudaIdealChannel> ch;
        std::vector<Terms> as;
        views_of(P, vt, ch, &as, 1);
        const int lead = int(ch.size());
        views_of(P, vt, ch, &as, 0);
        std::vector<uint64_t> idx;
        for (int i = 0; i < nseeds; i++) idx.push_back(first + i * 104729);
        CudaLean ln;
        if (!ln.init(vt, ch, lead, P.table_r, P.table_rb, P.radius, P.scan_fa, P.lean1, P.lean2, P.lean_slack, P.bucket, P.sites,
                     P.scheme == Scheme::AP         ? 0
                     : P.scheme == Scheme::SPLITMIX ? 1
                                                    : 2,
                     P.lean_meet)) {
            printf("the lean scan does not take this profile\n");
            return 1;
        }
        std::vector<std::vector<CudaSite>> o;
        std::vector<double> t;
        ln.run(idx, o);
        for (int r = 0; r < reps; r++) {
            const auto t0 = Clock::now();
            ln.run(idx, o);
            t.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
        }
        std::sort(t.begin(), t.end());
        printf("%s lean: %7.3f ms a world (%.3f-%.3f); %s\n", P.key.c_str(), 1e3 * t[t.size() / 2] / nseeds, 1e3 * t[0] / nseeds,
               1e3 * t.back() / nseeds, ln.stats().c_str());
        double worst = 0;
        int n = 0;
        for (int i = 0; i < nseeds && n < 40; i++) {
            Sampler S;
            S.reset(seed_of(P.scheme, idx[i]), P.world);
            for (size_t k = 0; k < std::min<size_t>(2, o[i].size()); k++, n++) {
                const double x = o[i][k].x, z = o[i][k].z;
                double cost = 0;
                std::string each;
                for (size_t c = 0; c < ch.size(); c++) {
                    double v = 0;
                    for (const auto &q : as[c])
                        for (int side = 0; side < 2; side++) {
                            const double f = std::ldexp(1., q.octave), px0 = x * f * (side ? STACK_B : 1),
                                         pz0 = z * f * (side ? STACK_B : 1);
                            const BlurShape &B = blur_shape(q.blur * f);
                            const int so = q.slope;
                            for (const auto &e : score_octaves(S, Terms{q}, side)) {
                                const Perlin &p = *e.o;
                                const double px = px0 + p.ox, pz = pz0 + p.oz, bx = std::floor(px), bz = std::floor(pz);
                                double sum = 0;
                                for (int a = -B.r + 1; a <= B.r; a++)
                                    for (int b = -B.r + 1; b <= B.r; b++) {
                                        double xu, xw, zu, zw;
                                        B.at(px - bx - a, xu, xw, slope_order(so, 0));
                                        B.at(pz - bz - b, zu, zw, slope_order(so, 1));
                                        for (int y = 0; y < 2; y++) {
                                            const int h =
                                                p.permutation[(p.permutation[(p.permutation[(int(int64_t(bx)) + a) & 255] + p.iy +
                                                                              y) &
                                                                             255] +
                                                               int(int64_t(bz)) + b) &
                                                              255] &
                                                15;
                                            sum += (y ? p.vy : 1 - p.vy) *
                                                   (gradient(h, 1, 0, 0) * xw * zu + (p.fy - y) * gradient(h, 0, 1, 0) * xu * zu +
                                                    gradient(h, 0, 0, 1) * xu * zw);
                                        }
                                    }
                                v += sum * e.k * std::pow(f * 1000, slope_order(so, 0) + slope_order(so, 1));
                            }
                        }
                    const double d = ((ch[c].abs ? std::fabs(v) : v) - ch[c].centre) / ch[c].width;
                    cost += .5 * d * d;
                    char l[64];
                    snprintf(l, sizeof l, " %.4f:%.2f", v, .5 * d * d);
                    each += l;
                }
                worst = std::max(worst, std::fabs(cost + o[i][k].fine));
                if (n < 3 || std::fabs(cost + o[i][k].fine) > .01)
                    printf("  world %d at %.0f %.0f: card %.3f, CPU %.3f (value:cost of each view%s)\n", i, x, z, -o[i][k].fine,
                           cost, each.c_str());
            }
        }
        printf("  %d places, costs apart by at most %.4f\n", n, worst);
        return 0;
    }
    // the scan of views, by k_vscan and by k_vpairs: time, and the places both keep
    if (!P.views.empty()) {
        std::vector<CudaTerm> vt;
        std::vector<CudaIdealChannel> ch;
        std::vector<Terms> as;
        views_of(P, vt, ch, &as);
        Terms all;
        for (const auto &t : as) all.insert(all.end(), t.begin(), t.end());
        const int64_t period = period_of(all);
        const auto copies = world_copies(period, P.table_r, P.table_rb, P.radius);
        std::vector<uint64_t> idx;
        for (int i = 0; i < nseeds; i++) idx.push_back(first + i * 104729);
        // each channel's tables, card against CPU, over two worlds
        for (size_t v = 0; v < ch.size(); v++) {
            const Terms &tv = as[v];
            const int64_t pv = period_of(tv);
            std::vector<CudaTerm> c(vt.begin() + ch[v].c0, vt.begin() + ch[v].c1);
            CudaTables ct;
            std::vector<std::vector<float>> A, B;
            const std::vector<uint64_t> two(idx.begin(), idx.begin() + 2);
            if (!ct.init(c, 0, pv, P.table_r, P.table_rb, 1, 2,
                         P.scheme == Scheme::AP         ? 0
                         : P.scheme == Scheme::SPLITMIX ? 1
                                                        : 2,
                         false, 2)) {
                printf("no room\n");
                return 1;
            }
            ct.tables_batch(two, A, B);
            double off[2] = {0, 0}, sq = 0;
            std::vector<float> t;
            Sampler S;
            for (int i = 0; i < 2; i++) {
                S.reset(seed_of(P.scheme, two[i]), P.world);
                for (int side = 0; side < 2; side++) {
                    build_table(S, tv, side, pv, side ? P.table_rb : P.table_r, t);
                    const auto &g = side ? B[i] : A[i];
                    for (size_t k = 0; k < t.size(); k++) {
                        off[side] = std::max(off[side], double(std::fabs(t[k] - g[k])));
                        sq += double(t[k]) * t[k] / double(t.size());
                    }
                }
            }
            printf("  view %zu (%zu terms, %d and %d a side): card and CPU apart by at most %.5f and %.5f, values %.4f rms\n", v,
                   tv.size(), int(pv / P.table_r), int(pv / P.table_rb), off[0], off[1], std::sqrt(sq / 4));
        }
        std::vector<std::vector<CudaSite>> o[2];
        printf("%s: views, tables %d and %d a side, %zu terms\n", P.key.c_str(), int(period / P.table_r),
               int(period / P.table_rb), vt.size());
        for (int w = ch.size() > 5; w < 2; w++) {
            setenv("OCTAVIAN_VSCAN", w ? "1" : "0", 1);
            CudaIdeal ci;
            if (!ci.init_views(vt, ch, period, P.table_r, P.table_rb, P.scan_fa, P.places * 16, copies, P.bucket, P.sites, 64,
                               P.scheme == Scheme::AP         ? 0
                               : P.scheme == Scheme::SPLITMIX ? 1
                                                              : 2,
                               w ? P.stacks : 1)) {
                printf("no room on the card\n");
                return 1;
            }
            std::vector<double> t;
            ci.run(idx, o[w]);
            for (int r = 0; r < reps; r++) {
                const auto t0 = Clock::now();
                ci.run(idx, o[w]);
                t.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            std::sort(t.begin(), t.end());
            size_t n = 0;
            for (const auto &v : o[w]) n += v.size();
            printf("  %-8s %7.3f ms a world (%.3f-%.3f), %.1f places a world\n", w ? "k_vpairs" : "k_vscan",
                   1e3 * t[t.size() / 2] / nseeds, 1e3 * t[0] / nseeds, 1e3 * t.back() / nseeds, double(n) / nseeds);
        }
        // what several settings FA:STACKS,.. find of the best places that all cells together give (8 worlds; the same
        // place: within a cell)
        if (const char *e = getenv("OCTAVIAN_SCANREF")) {
            const std::vector<uint64_t> few(idx.begin(), idx.begin() + std::min(8, nseeds));
            std::vector<std::vector<CudaSite>> all, got;
            {
                CudaIdeal ci;
                if (!ci.init_views(vt, ch, period, P.table_r, P.table_rb, 1., P.places * 16, copies, P.bucket, P.sites, 16,
                                   P.scheme == Scheme::AP         ? 0
                                   : P.scheme == Scheme::SPLITMIX ? 1
                                                                  : 2,
                                   1))
                    return 1;
                ci.run(few, all);
            }
            for (auto &v : all)
                std::sort(v.begin(), v.end(), [](const CudaSite &a, const CudaSite &b) { return a.score > b.score; });
            std::stringstream list(e);
            std::string one;
            while (std::getline(list, one, ',')) {
                const double fa = std::stod(one);
                const int stacks = std::stoi(one.substr(one.find(':') + 1));
                CudaIdeal ci;
                if (!ci.init_views(vt, ch, period, P.table_r, P.table_rb, fa, P.places * 16, copies, P.bucket, P.sites, 16,
                                   P.scheme == Scheme::AP         ? 0
                                   : P.scheme == Scheme::SPLITMIX ? 1
                                                                  : 2,
                                   stacks))
                    return 1;
                std::vector<double> t;
                std::vector<std::vector<CudaSite>> x;
                ci.run(idx, x);
                for (int r = 0; r < reps; r++) {
                    const auto t0 = Clock::now();
                    ci.run(idx, x);
                    t.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
                }
                std::sort(t.begin(), t.end());
                ci.run(few, got);
                size_t n = 0, in[4] = {0, 0, 0, 0}, of[4] = {0, 0, 0, 0};
                const int lim[4] = {20, 200, 2000, 1 << 30};
                const int64_t d = std::max(P.table_r, P.table_rb);
                for (size_t w = 0; w < few.size(); w++) {
                    std::map<std::pair<int64_t, int64_t>, std::vector<std::pair<int, int>>> at;
                    for (const auto &q : got[w])
                        at[{int64_t(std::floor(double(q.x) / d)), int64_t(std::floor(double(q.z) / d))}].push_back({q.x, q.z});
                    n += got[w].size();
                    for (size_t i = 0; i < all[w].size(); i++) {
                        bool hit = false;
                        const auto &q = all[w][i];
                        const int64_t bx = int64_t(std::floor(double(q.x) / d)), bz = int64_t(std::floor(double(q.z) / d));
                        for (int a = -1; a < 2 && !hit; a++)
                            for (int b = -1; b < 2 && !hit; b++) {
                                auto it = at.find({bx + a, bz + b});
                                if (it != at.end())
                                    for (const auto &c : it->second)
                                        hit |= std::abs(c.first - q.x) <= d && std::abs(c.second - q.z) <= d;
                            }
                        for (int l = 0; l < 4; l++)
                            if (i < size_t(lim[l])) {
                                of[l]++;
                                in[l] += hit;
                            }
                    }
                }
                printf(
                    "  fa %.4f of %d stack%s: %7.3f ms a world, %.0f places; of the best 20, 200, 2000 and all: %.3f %.3f %.3f %.3f\n",
                    fa, stacks, stacks > 1 ? "s" : "", 1e3 * t[t.size() / 2] / nseeds, double(n) / double(few.size()),
                    double(in[0]) / double(of[0]), double(in[1]) / double(of[1]), double(in[2]) / double(of[2]),
                    double(in[3]) / double(of[3]));
            }
            return 0;
        }
        if (o[0].empty()) return 0; // (more than five channels: k_vpairs alone)
        size_t n = 0, same = 0;
        double worst = 0;
        for (int i = 0; i < nseeds; i++) {
            auto key = [](const CudaSite &s) { return (uint64_t(uint32_t(s.x)) << 32) | uint32_t(s.z); };
            std::vector<std::pair<uint64_t, float>> a;
            for (const auto &s : o[0][i]) a.push_back({key(s), s.score});
            std::sort(a.begin(), a.end());
            for (const auto &s : o[1][i]) {
                n++;
                auto it = std::lower_bound(a.begin(), a.end(), std::make_pair(key(s), -1e9f));
                if (it != a.end() && it->first == key(s)) {
                    same++;
                    worst = std::max(worst, double(std::fabs(it->second - s.score)));
                }
            }
        }
        for (int i = 0; i < std::min(nseeds, 12); i++) {
            const CudaSite *b = nullptr;
            for (const auto &s : o[1][i])
                if (!b || s.score > b->score) b = &s;
            if (b) printf("  world %d best %.3f at %d %d (%zu places)\n", i, b->score, b->x, b->z, o[1][i].size());
        }
        printf("  the same place in both: %zu of %zu, scores apart by at most %.5f\n", same, n, worst);
        return 0;
    }
    if (!P.ideals.empty()) {
        printf("%s: an ideal profile, not covered\n", P.key.c_str());
        return 0;
    }
    // the band scan: time (OCTAVIAN_SCAN_PROFILE=64: its parts), and the places' hash
    if (!P.bands.empty()) {
        std::vector<CudaTerm> terms, ft;
        std::vector<std::pair<int, int>> br, fb;
        std::vector<double> bc, bh;
        Terms all;
        auto add = [&](const Profile::Term &t, double blur, std::vector<CudaTerm> &to) {
            const NoiseConfig &cf = CONFIGS[P.world][t.channel];
            const OctavePlan plan(cf);
            const int j = plan.index_of(t.octave);
            if (j < 0) return;
            const uint64_t *salt = octave_salt(t.octave);
            to.push_back({cf.a, cf.b, salt[0], salt[1], plan.frequency[j], plan.factor * plan.weight[j], t.coef, blur,
                          blur > 0 && t.exact});
        };
        for (const auto &b : P.bands) {
            const int f = int(terms.size()), g = int(ft.size());
            for (const auto &t : P.coarse)
                if (t.channel == b.channel) {
                    add(t, t.blur, terms);
                    all.push_back(t);
                }
            for (const auto &t : P.fine)
                if (t.channel == b.channel) add(t, 0, ft);
            br.push_back({f, int(terms.size())});
            fb.push_back({g, int(ft.size())});
            bc.push_back(b.centre);
            bh.push_back(b.half);
        }
        const int64_t period = period_of(all);
        const auto copies = world_copies(period, P.table_r, P.table_rb, P.radius);
        std::vector<uint64_t> idx;
        for (int i = 0; i < nseeds; i++) idx.push_back(first + i * 104729);
        CudaTables ct;
        if (!ct.init(terms, 0, period, P.table_r, P.table_rb, 1, 16,
                     P.scheme == Scheme::AP         ? 0
                     : P.scheme == Scheme::SPLITMIX ? 1
                                                    : 2) ||
            !ct.band_init(br, bc, bh, P.band_r, P.scan_fa, P.scan_stride, P.places * 16, copies) ||
            !ct.fine_init(ft, P.bucket, P.fine_step, P.fine_half, P.sites, fb, bc, bh)) {
            printf("no room on the card\n");
            return 1;
        }
        std::vector<std::vector<CudaCand>> cand;
        std::vector<uint8_t> ok;
        std::vector<double> t;
        uint64_t h = 0;
        size_t n = 0;
        for (int r = -1; r < reps; r++) {
            const auto t0 = Clock::now();
            h = 0;
            n = 0;
            for (int at = 0; at < nseeds; at += 16) {
                const std::vector<uint64_t> part(idx.begin() + at, idx.begin() + std::min(nseeds, at + 16));
                ct.band_batch(part, cand, ok);
                for (size_t i = 0; i < part.size(); i++)
                    for (const auto &s : ct.sites[i]) {
                        n++;
                        h += mix(mix((uint64_t(uint32_t(s.x)) << 32) | uint32_t(s.z)) + uint64_t(at + i) +
                                 mix(uint64_t(std::lround(s.fine * 1e2) + 100000)));
                    }
            }
            if (r >= 0) t.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
        }
        std::sort(t.begin(), t.end());
        printf("%s: band scan of the views, tables %d and %d a side: %.3f ms a world (%.3f-%.3f), %.0f places, hash %016llx\n",
               P.key.c_str(), int(period / P.table_r), int(period / P.table_rb), 1e3 * t[t.size() / 2] / nseeds,
               1e3 * t[0] / nseeds, 1e3 * t.back() / nseeds, double(n) / nseeds, (unsigned long long)h);
        return 0;
    }
    auto term = [&](const Profile::Term &t, double blur) {
        const NoiseConfig &cf = CONFIGS[P.world][t.channel];
        const OctavePlan plan(cf);
        const int j = plan.index_of(t.octave);
        const uint64_t *salt = octave_salt(t.octave);
        return CudaTerm{
            cf.a, cf.b, salt[0], salt[1], plan.frequency[j], plan.factor * plan.weight[j], t.coef, blur, blur > 0 && t.exact};
    };
    std::vector<CudaTerm> coarse, fine;
    for (const auto &t : P.coarse) coarse.push_back(term(t, t.blur));
    for (const auto &t : P.fine) fine.push_back(term(t, 0));
    const int64_t period = period_of(P.coarse);
    const auto copies = world_copies(period, P.table_r, P.table_rb, P.radius);
    CudaTables ct;
    if (!ct.init(coarse, P.amp_terms, period, P.table_r, P.table_rb, std::max(1, P.amp_sub), 256, 1) ||
        !ct.scan_init(P.scan_fa, P.scan_stride, P.places * 16, copies) ||
        !ct.fine_init(fine, P.bucket, P.fine_step, P.fine_half, P.sites) || !ct.quick_init(P.sites)) {
        printf("no room on the card\n");
        return 1;
    }
    std::vector<uint64_t> idx;
    for (int i = 0; i < nseeds; i++) idx.push_back(first + i * 104729);
    auto report = [&](const char *what, size_t n, std::vector<double> &t, uint64_t h) {
        std::sort(t.begin(), t.end());
        printf("  %-10s %6.3f ms a seed (%.3f-%.3f); hash %016llx\n", what, 1e3 * t[t.size() / 2] / n, 1e3 * t[0] / n,
               1e3 * t.back() / n, (unsigned long long)h);
    };
    printf("%s: tables %d and %d a side, %zu terms, %zu copies a cell and axis\n", P.key.c_str(), int(period / P.table_r),
           int(period / P.table_rb), coarse.size(), copies.empty() ? 0 : copies[0].size());
    std::vector<float> amax;
    std::vector<double> t;
    uint64_t h = 0;
    size_t sites = 0;
    ct.quick_batch(idx, amax);
    for (int r = 0; r < reps; r++) {
        const auto t0 = Clock::now();
        ct.quick_batch(idx, amax);
        t.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
    }
    for (int i = 0; i < nseeds; i++)
        for (const auto &s : ct.sites[i]) {
            sites++;
            h += mix(mix((uint64_t(uint32_t(s.x)) << 32) | uint32_t(s.z)) + uint64_t(i) +
                     mix(uint64_t(std::lround(s.fine * 1e3) + 100000)));
        }
    report("scan", nseeds, t, h);
    printf("  %.0f sites a seed\n", double(sites) / nseeds);
    if (P.share_top > 0) { // the looks at the sites, as engines/anywhere.cpp takes them
        const Target T(P.biome, P.y);
        FloodRule R;
        std::vector<uint8_t> table;
        CudaFlood cf;
        if (!flood_rule(T, P.world, P.region == "bounded", R, table) || !cf.init(R, table, 1, 2048, 64, size_t(1) << 28)) {
            printf("no room for the floods\n");
            return 1;
        }
        std::vector<SharePlace> one, two;
        std::vector<ShareResult> r1, r2;
        const int side = 2 * P.share_half + 1, least = std::max(1, int(std::ceil(P.share_min * side * side)));
        for (int i = 0; i < nseeds; i++)
            for (const auto &s : ct.sites[i]) one.push_back({i, s.fx, s.fz});
        const int step1 = std::max(1, P.share_step * P.share_half / 2);
        cf.share(idx, one, step1, 2, true, r1);
        t.clear();
        for (int r = 0; r < reps; r++) {
            const auto t0 = Clock::now();
            cf.share(idx, one, step1, 2, true, r1);
            t.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
        }
        h = 0;
        long hit = 0;
        for (size_t i = 0; i < one.size(); i++) {
            h += mix(mix((uint64_t(uint32_t(one[i].x)) << 32) | uint32_t(one[i].z)) + uint64_t(r1[i].count));
            hit += r1[i].count > 0;
            if (r1[i].count > 0) two.push_back(one[i]);
        }
        report("first look", nseeds, t, h);
        printf("  %.0f places a seed, %.0f with a point\n", double(one.size()) / nseeds, double(hit) / nseeds);
        auto full = [&] { cf.share(idx, two, P.share_step, P.share_half, true, r2); };
        full();
        t.clear();
        for (int r = 0; r < reps; r++) {
            const auto t0 = Clock::now();
            full();
            t.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
        }
        h = 0;
        hit = 0;
        for (size_t i = 0; i < two.size(); i++)
            if (r2[i].count >= least) {
                hit++;
                h += mix(mix((uint64_t(uint32_t(two[i].x)) << 32) | uint32_t(two[i].z)) + uint64_t(r2[i].count));
            }
        report("full look", nseeds, t, h);
        printf("  %.0f places a seed, %.0f reach the share\n", double(two.size()) / nseeds, double(hit) / nseeds);
        // the looks without the shift and the short octaves: time, how far the counts move, how many places change sides
        auto cheap = [&](auto &f) {
            if constexpr (requires { f.look_min; })
                for (int lm : {1, 16, 32, 64}) {
                    f.look_min = lm;
                    std::vector<ShareResult> r3;
                    auto take = [&](const char *what, const std::vector<SharePlace> &pl, int st, int half,
                                    const std::vector<ShareResult> &ref, int need) {
                        f.share(idx, pl, st, half, false, r3);
                        t.clear();
                        for (int r = 0; r < reps; r++) {
                            const auto t0 = Clock::now();
                            f.share(idx, pl, st, half, false, r3);
                            t.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
                        }
                        long in = 0, both = 0, sum = 0;
                        double sq = 0;
                        h = 0;
                        for (size_t i = 0; i < pl.size(); i++) {
                            const int d = r3[i].count - ref[i].count;
                            sq += double(d) * d;
                            sum += d;
                            in += r3[i].count >= need;
                            both += r3[i].count >= need && ref[i].count >= need;
                            h += mix(uint64_t(r3[i].count) + i);
                        }
                        report(what, nseeds, t, h);
                        printf(
                            "  no shift, periods from %d: counts off by %.2f rms, %.3f mean; %ld reach %d, %ld of them with all octaves\n",
                            lm, std::sqrt(sq / std::max<size_t>(1, pl.size())), double(sum) / std::max<size_t>(1, pl.size()), in,
                            need, both);
                    };
                    take("  first", one, step1, 2, r1, 3);
                    take("  full", two, P.share_step, P.share_half, r2, least);
                }
        };
        cheap(cf);
    }
    if (P.amp > -1e29)
        for (int sub : {P.amp_sub, 1}) {
            std::vector<uint64_t> many;
            for (int i = 0; i < (sub > 1 ? 4096 : 512); i++) many.push_back(first + i);
            std::vector<float> v;
            ct.screen(many, v, sub);
            t.clear();
            for (int r = 0; r < reps; r++) {
                const auto t0 = Clock::now();
                ct.screen(many, v, sub);
                t.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            h = 0;
            for (const float x : v) h = mix(h + uint64_t(std::lround(x * 1e4)));
            report(sub > 1 ? "screen" : "screen 1", many.size(), t, h);
            if (sub == 1) break;
        }
    // the world screens: time, and the largest difference from the CPU's over 40 worlds
    if (P.worth_tilt != 0) {
        std::vector<uint64_t> many;
        for (int i = 0; i < 4096; i++) many.push_back(first + i);
        std::vector<float> v;
        const int64_t period = period_of(P.coarse);
        auto run = [&](const char *what, const Terms &terms, int sub, auto &&f) {
            if (!f()) {
                printf("%s: not a term it takes\n", what);
                return;
            }
            t.clear();
            for (int r = 0; r < reps; r++) {
                const auto t0 = Clock::now();
                f();
                t.push_back(std::chrono::duration<double>(Clock::now() - t0).count());
            }
            double off = 0;
            Sampler S;
            std::vector<float> tab;
            for (int i = 0; i < 40; i++) {
                S.reset(seed_of(P.scheme, many[i]), P.world);
                off =
                    std::max(off, std::fabs(world_worth(S, terms, period, P.table_r, P.table_rb, P.worth_tilt, sub, tab) - v[i]));
            }
            h = 0;
            for (const float x : v) h = mix(h + uint64_t(std::lround(x * 1e3)));
            report(what, many.size(), t, h);
            printf("  sub %d: at most %.4f from the CPU's\n", sub, off);
        };
        const Terms one(P.coarse.begin(), P.coarse.begin() + 1);
        for (int sub : {1, 2, 4, 8}) run("first cut", one, sub, [&] { return ct.first(many, v, float(P.worth_tilt), sub); });
        run("worth", P.coarse, P.worth_sub, [&] {
            ct.worth(many, v, float(P.worth_tilt), P.worth_sub);
            return true;
        });
    }
}
