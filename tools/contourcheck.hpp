// tools/contourcheck.hpp: the contour floods on known patches (included by engines/anywhere.cpp): anywhere contourcheck
// PROFILE FILE [REPEATS=3], a line of FILE: seed x z exact (quarts, a cell of the patch).
// A line each: the estimate, the exact count from the start it gives back, the known count; then the time of the floods
// alone, each its own world and 32 places a world.
static int contour_check(int argc, char **argv) {
    using namespace octavian;
    const Profile P = Profile::load(argv[2]);
    const Target T(P.biome, P.y);
    FloodRule R;
    std::vector<uint8_t> table;
    if (!flood_rule(T, P.world, P.region == "bounded", R, table)) return 1;
    std::ifstream in(argv[3]);
    std::string l;
    std::vector<FloodJob> jobs;
    std::vector<uint64_t> known;
    long long s, x, z, e;
    const int reps = argc > 4 ? atoi(argv[4]) : 3;
    while (std::getline(in, l)) {
        std::istringstream q(l);
        if (q >> s >> x >> z >> e) {
            jobs.push_back({uint64_t(s), int(x), int(z)});
            known.push_back(uint64_t(e));
        }
    }
    FloodStep c = flood_step(P.floods.at(0), P.window, P.world), one;
    {
        FloodSpec o;
        o.step = 1;
        o.next = 0;
        one = flood_step(o, P.window, P.world);
    }
    c.min_cells = 0;
    CudaFlood a, d;
    if (!a.init(R, table, 2, 2048, c.half) || !d.init(R, table, 2, 256, P.window, size_t(3) << 28, 1u << 17)) {
        printf("no room on the card\n");
        return 1;
    }
    std::vector<FloodResult> r, f, at;
    if (!a.run(jobs, {c}, {}, r)) {
        printf("card failed: %s\n", CudaTables::error());
        return 1;
    }
    const std::vector<ContourMore> more = a.more;
    std::vector<std::array<uint64_t, 5>> got(jobs.size());
    std::vector<FloodJob> all;
    for (size_t i = 0; i < jobs.size(); i++)
        for (int k = 0; k < 5; k++)
            all.push_back({jobs[i].index, r[i].cells[0] ? more[i].x[k] : jobs[i].x, r[i].cells[0] ? more[i].z[k] : jobs[i].z});
    if (!a.run(all, {}, probe_rings(P.probe_step, P.probe_rings), at)) return 1;
    for (size_t i = 0; i < all.size(); i++) {
        all[i].x = at[i].x;
        all[i].z = at[i].z;
    }
    if (!d.run(all, {one}, {}, f)) {
        printf("card failed in the count\n");
        return 1;
    }
    for (size_t i = 0; i < jobs.size(); i++) {
        printf("%lld %d %d %llu est %llu edge %u name %08x exact", (long long)jobs[i].index, jobs[i].x, jobs[i].z,
               (unsigned long long)known[i], (unsigned long long)r[i].cells[0] * c.step * c.step * 16, r[i].edge, more[i].id[0]);
        for (int k = 0; k < 5; k++)
            printf(" %llu", at[i * 5 + k].flags & FLOOD_NO_START ? 0ull : (unsigned long long)f[i * 5 + k].cells[0] * 16);
        printf("\n");
    }
    { // the same component from other places: one name
        std::vector<FloodJob> two;
        for (size_t i = 0; i < jobs.size(); i++)
            if (r[i].cells[0]) two.push_back({jobs[i].index, more[i].x[1], more[i].z[1]});
        std::vector<FloodResult> q;
        if (!a.run(two, {c}, {}, q)) return 1;
        int same = 0, one = 0;
        size_t n = 0;
        for (size_t i = 0; i < jobs.size(); i++)
            if (r[i].cells[0]) {
                const uint32_t *x = more[i].id, *y = a.more[n++].id;
                int k = 0;
                for (int h = 0; h < 4; h++) k += x[h] == y[h];
                same += k > 0;
                one += k == 4;
            }
        printf("# from another start in it: %zu components, %d known again, %d with all four numbers\n", two.size(), same, one);
    }
    for (int v = 0; v < 5; v++) {
        a.contour_warps = v == 0 ? 1 : v == 1 ? 2 : v == 2 ? 8 : 4;
        a.contour_seen = v < 4;
        printf("# %d warps a block, seen %s\n", a.contour_warps, a.contour_seen ? "in the card's memory" : "in the block");
        auto time = [&](const char *name, const std::vector<FloodJob> &j) {
            double best = 1e9;
            for (int k = 0; k < reps; k++) {
                const auto t = std::chrono::steady_clock::now();
                if (!a.run(j, {c}, {}, r)) return;
                best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
            }
            double cells = 0, tl = 0;
            for (const auto &q : r) {
                cells += q.cells[0];
                tl += q.cells[1];
            }
            printf("#   %s: %zu floods, %.2f us each, %.0f cells each, %.1f tiles each\n", name, j.size(), 1e6 * best / j.size(),
                   cells / j.size(), tl / j.size());
            fflush(stdout);
        };
        std::vector<FloodJob> own, few, off;
        while (own.size() < 8192)
            for (const auto &q : jobs) own.push_back(q);
        for (const auto &q : jobs)
            for (int k = 0; k < 32 && few.size() < 8192; k++) few.push_back({q.index, q.x, q.z});
        for (const auto &q : jobs)
            for (int k = 0; k < 32 && off.size() < 8192; k++) off.push_back({q.index, q.x + 40000 + 1000 * k, q.z});
        time("known, a world each", own);
        time("known, 32 a world", few);
        time("anywhere, 32 a world", off);
    }
    return 0;
}
