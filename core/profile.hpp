// core/profile.hpp: a search's settings for one target, read from profiles/WORLD/REGION/BIOME.prof. One directive a line, '#'
// starts a comment. docs/PROFILES.md lists the directives and the key=value overrides of the command line (Profile::set).
//
// What is not said there:
//   cut       the stack with the larger predicted spread is made first. Without skip=Z the other one is left out only when even
//             its exact bound could not bring the sum back
//   ring=     R:W may stand twice: 16 points
//   seq       with a `joint` line KEEP2 is not used, but for every=2: then it comes before the joint worth
//   view ..   slope: each of the two slopes against CENTRE 0. curve: half the second slope along x less that along z, and the
//             slope along both. fd (slope, curve): from the differences between the cells of the sum's own table, which a value
//             view of the same terms shares, in place of tables of their own. curve .. move: the stacks' curves and slopes (of
//             a slope view of the same terms) move that channel's first value view and its slopes to the middle of each pair of
//             cells, which lie up to half a cell apart. energy: each stack's mean square, under the terms' blur, of what the sum
//             of a channel's terms leaves over a plane; channels and stacks are added up, without the stacks' product. A
//             ragged narrow band has little of it. The sum is taken twice a cell of the tables, or four times if the finest
//             octave's lattice needs it
//   lean      a quarter of the scan line's FA is the share of each stack's cells that is paired the deepest
#pragma once
#include "biome.hpp"
#include "gate.hpp"
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace octavian {

inline Channel channel_of(const std::string &s) {
    for (int c = 0; c < 6; c++)
        if (s == CHANNEL_NAMES[c]) return Channel(c);
    if (s == "vegetation") return Humidity;
    if (s == "ridge") return Weirdness;
    throw std::runtime_error("unknown channel " + s);
}

// ring: points (x, z in quarts, weight) that count beside the origin
struct CutSpec {
    Channel channel;
    std::vector<int> octaves;
    bool le = true;
    double value = 0, skip = 0, first = 0;
    std::vector<std::array<double, 3>> ring;
};
struct OriginCond {
    Channel channel;
    bool le = true;
    double value = 0;
};
struct LookSpec {
    Channel channel;
    int radius = 0, stat = 0;
    bool le = true;
    double value = 0;
    int octaves() const { return channel == Temperature || channel == Humidity ? 2 : 3; }
}; // stat: 0 mean, 1 min, 2 max
// a (0, 0) profile's running cost of a seed, in nats (what its large patches rarely have costs more): phasecost, from
// the RNG alone, then each disc line adds its own;
// after each the seed goes on only while the cost is at most that line's LIMIT
// WEIGHT s(2 d) a stack, d: the y-phase's distance from CENTRE (at most .5), s(t) = t^2 (3 - 2 t)
struct PhaseCost {
    Channel channel;
    int octave;
    double centre, weight;
};
// (v - CENTRE)^2 / (2 WIDTH^2), v: the mean of the octaves' sum over the points (quarts); var: plus their variance over
// the points / (2 var^2)
struct DiscSpec {
    Channel channel;
    std::vector<int> octaves;
    double centre = 0, width = 1, blur = 0;
    std::vector<std::pair<double, double>> points;
    bool abs = false;
    double limit = 0, z = 2, var = 0;
    std::string text;
};
// the soft area (areagrid, areachannel and area lines): how much of the climate around the origin suits the target. S =
// -log mean over the grid's points of exp(-sum over the channels (v - CENTRE)^2 / (2 WIDTH^2)), v: the channel's sum
// over the octaves its area lines name. While some of them are not made yet, S is that of the mean's expectation over
// them: each adds its variance (told by its y-phase) to WIDTH^2 and a factor WIDTH / sqrt(WIDTH^2 + variance). So one
// centre and width a channel serve every stage, from the phases alone to the last octave.
// abs: -CENTRE suits as well as CENTRE; base (with areablur, where a far CENTRE is a tilt): the term at v = 0, taken
// off so that S stays near 0
struct AreaChannel {
    Channel channel;
    double centre = 0, width = 1;
    bool abs = false;
    double base = 0;
};
// an octave of a channel: S at most limit[0] with its first stack (the one of more variance), limit[1] with both
struct AreaStep {
    int ch = 0, octave = 0;
    double limit[2] = {0, 0};
};
struct AreaGrid {
    // blur (areablur): the octaves blurred over so many quarts at the points, a square of 3 x 3 or 5 x 5
    // (area_blurred); points STEP apart out to REACH quarts from the origin; diag: every other one, as a chessboard's
    // black squares
    double step = 0, reach = 0;
    bool diag = false;
    double blur = 0;
    std::vector<std::pair<int, int>> points() const {
        std::vector<std::pair<int, int>> p;
        const int m = step > 0 ? int(reach / step + 1e-6) : 0;
        for (int z = -m; z <= m; z++)
            for (int x = -m; x <= m; x++)
                if (double(x * x + z * z) * step * step <= reach * reach * 1.0001 && (!diag || !((x + z) & 1)))
                    p.push_back({x, z});
        return p;
    }
};
// an octave's variance (weight 1) at a random x and z, given its y-phase f: AREA_VA W(f) + AREA_VB S(f), W = (1 - t)^2
// + t^2, S = (1 - t)^2 f^2 + t^2 (1 - f)^2, t = fade(f) (perlin_var, its x and z averaged)
constexpr double AREA_VA = 1.25 * 0.0593850593850594 * 0.7835497835497835,
                 AREA_VB = 0.75 * 0.7835497835497835 * 0.7835497835497835;
inline double area_var(double f) {
    const double t = f * f * f * (f * (f * 6 - 15) + 10), a = (1 - t) * (1 - t), b = t * t;
    return AREA_VA * (a + b) + AREA_VB * (a * f * f + b * (1 - f) * (1 - f));
}
// the same for an octave under areablur: the lattice corners' shape w(u) = 1 - fade(|u|) blurred is taken as a Gaussian
// of variance s^2 = blur^2 + AREA_TAU2 (in lattice cells), and u w(u) as AREA_TAU2 / s^2 times u times that
constexpr double AREA_TAU2 = 2 * (1 / 3. - 6 / 8. + 15 / 7. - 10 / 6.); // (w's own variance)
// lattice corners taken on each side of the outermost points
inline int area_blur_reach(double s2) { return std::max(1, int(std::ceil(1.8 * std::sqrt(s2)))); }
inline double area_blur_s2(double blur, double frequency) { return blur * blur * frequency * frequency + AREA_TAU2; }
struct AreaVar {
    double va = AREA_VA, vb = AREA_VB;
    double at(double f) const {
        const double t = f * f * f * (f * (f * 6 - 15) + 10), a = (1 - t) * (1 - t), b = t * t;
        return va * (a + b) + vb * (a * f * f + b * (1 - f) * (1 - f));
    }
};
inline AreaVar area_var_of(double blur, double frequency) {
    if (blur <= 0) return {};
    const double s = std::sqrt(area_blur_s2(blur, frequency)), x0 = 1 / (2 * std::sqrt(M_PI) * s),
                 x1 = AREA_TAU2 * AREA_TAU2 / (4 * std::sqrt(M_PI) * s * s * s);
    return {1.25 * x1 * x0, .75 * x0 * x0};
}
// a channel's part of -log of the integrand at one point: v so far, var: of what is not made
inline double area_term(const AreaChannel &c, double v, double var) {
    const double w2 = c.width * c.width + var, e = (c.abs ? std::fabs(v) : v) - c.centre;
    return .5 * std::log(w2 / (c.width * c.width)) + e * e / (2 * w2) -
           (c.abs ? std::log1p(std::exp(-2 * std::fabs(v) * c.centre / w2)) : 0.) - c.base;
}
// before the floods at (0, 0): of the first N points of a (2 half + 1)^2 lattice around the origin, taken in a spread
// order, at least M hold the target by the octaves up to `lowpass` alone (no shift), for every check (N, M) in turn. A
// patch of X has that much target around the origin wherever in it the origin lies; most seeds that reach the floods do
// not, and a flood costs 5-20 times the count
struct CountSpec { // (wscale: the weirdness times this, as a flood's w=: rivers)
    int step = 0, half = 0, lowpass = -5;
    float wscale = 1;
    std::vector<std::pair<int, int>> checks;
    // every 8th cell's row and column first, then every 4th, .., each lot spread by the plastic number's sequence
    std::vector<std::pair<int, int>> points() const {
        std::vector<std::pair<int, int>> out;
        if (!step) return out;
        for (int s = 8; s; s /= 2) {
            std::vector<std::pair<double, std::pair<int, int>>> lot;
            for (int j = -half; j <= half; j++)
                for (int i = -half; i <= half; i++)
                    if (i % s == 0 && j % s == 0 && (s == 8 || i % (2 * s) || j % (2 * s))) {
                        const double u = i * .7548776662466927 + j * .5698402909980532;
                        lot.push_back({u - std::floor(u), {i, j}});
                    }
            std::sort(lot.begin(), lot.end());
            for (const auto &q : lot) out.push_back(q.second);
        }
        out.resize(std::min(out.size(), size_t(checks.back().first)));
        return out;
    }
};
// contour: 1: a contour flood on the lattice itself; more: one by tiles (core/gpu/contour.cuh), the other channels on a
// lattice of so many quarts; starts (whole world): places of one component that go on; lowpass: the octaves up to this
// number only, no shift; wscale (surface targets): the weirdness times this before the rule, under 1 a wider river
// band; near (at the origin, 0-2): the target cells of (2 near + 1)^2 around the origin all start the flood
struct FloodSpec {
    int step = 4;
    bool conn8 = false;
    double next = 0;
    int lowpass = 99;
    float wscale = 1;
    int near = 0;
    int contour = 0;
    int starts = 0;
    int mean = 0;
};

struct Profile {
    std::string path, text, key; // key: world/region/biome
    int biome = -1, y = 256;
    World world = SB;
    std::string region = "origin";
    Scheme scheme = Scheme::AP;
    Gate gate;
    std::vector<CutSpec> cuts;
    std::vector<OriginCond> conds;
    std::vector<LookSpec> looks;
    std::vector<PhaseCost> phasecost;
    double phasecost_limit = 1e30;
    // the same sum asked inside the gate and then forgotten (the discs' running cost starts at 0): no stage, no pass
    // over the gated seeds
    std::vector<PhaseCost> gatecost;
    double gatecost_limit = 1e30;
    // gatesteps HALF LIMIT1 LIMIT2 (0: none): the card's gate takes the phasecost line itself, in steps
    // (core/gpu/cudagate.cu, gate_steps)
    double step_half = 0, step_limit[2] = {0, 0};
    std::vector<DiscSpec> discs;
    AreaGrid area_grid;
    std::vector<AreaChannel> area_channels;
    std::vector<AreaStep> areas;
    std::vector<FloodSpec> floods;
    CountSpec count;
    double candidate = 0;
    int window = 1500;
    bool zoom = true;
    // (0, 0) on the card: the cuts' cascade with the looks right after the cuts (core/gpu/cudacuts.cu); pays where the
    // looks are strong and mostly use the cuts' octaves
    bool cascade = false;
    int ring_r = 0, ring_k = 0, ring_m = 0; // the ring look before the floods (0: none)
    // ---- anywhere (bounded, unbounded)
    // blur: Gaussian, in quarts; exact: in closed form (tables.hpp), not of the table's samples; slope: blurshape.hpp,
    // in 1000 quarts (views)
    struct Term {
        Channel channel;
        int octave;
        double coef;
        double blur = 0;
        bool exact = false;
        int slope = 0;
    };
    // linear scores of octaves (value at y = 0, both stacks summed, times factor)
    std::vector<Term> coarse, fine;
    // stack A and stack B table resolutions (quarts; must divide the period)
    int table_r = 256, table_rb = 128;
    // the cells that the screens of whole worlds (worth, first) count their sub in; 0: the scan's. table= leaves them
    // where the profile has them: the choice of worlds is not the scan's business
    int screen_r = 0, screen_rb = 0;
    int64_t screen(int side) const { return side ? (screen_rb ? screen_rb : table_rb) : (screen_r ? screen_r : table_r); }
    double blur = 0; // Gaussian blur of the tables, in table cells (0: none)
    // the coarse terms' own blurs in closed form (table ... exact)
    bool exact_blur = false;
    // seed screen: max(A) + max(B) of the tables of the first amp_terms coarse terms
    double amp = -1e30;
    int amp_terms = 0; // (0: all)
    // a first estimate on tables amp_sub times coarser, which must reach amp - margin
    int amp_sub = 0;
    double amp_margin = 0.01;
    // before it, a cheap first cut: the worth by the first terms only, on coarser tables (first_sub 0: none)
    double first_min = 0;
    int first_sub = 0, first_terms = 1;
    double first_keep = 0;
    void joint_option(const std::string &o) {
        if (o.rfind("lead=", 0) == 0) joint_lead = o.substr(5);
        else if (o.rfind("side=", 0) == 0) joint_side = std::stoi(o.substr(5));
        else if (o.rfind("bar=", 0) == 0) joint_bar = std::stod(o.substr(4));
        else if (o.rfind("every=", 0) == 0) joint_every = std::stoi(o.substr(6));
        else throw std::runtime_error("joint: " + o);
    }
    // `worth .. peaks=BAR1:BAR2`: the worth from the few cells that carry it, no tables (core/gpu/cudaseq.h, CudaPairs;
    // 0: tables)
    void set_peaks(const std::string &v) {
        const auto c = v.find(':');
        worth_bar1 = std::stod(v);
        worth_bar2 = c == std::string::npos ? worth_bar1 : std::stod(v.substr(c + 1));
    }
    // VALUE:SUB[:TERMS], or ~SHARE:SUB[:TERMS]
    void set_first(const std::string &v) {
        first_sub = 0;
        first_terms = 1;
        first_keep = 0;
        char c;
        const bool share = !v.empty() && v[0] == '~';
        std::istringstream in(share ? v.substr(1) : v);
        in >> first_min >> c >> first_sub >> c >> first_terms;
        if (share) first_keep = first_min;
    }
    // joint KEEP [lead=h-8] [side=1|2|4] [bar=SDS]: after the sequences, the share of the worlds kept by the joint
    // worth of all terms, from the cells that carry it (core/gpu/jointworth.cuh); in place of seq's second share, the
    // first cut and the tables
    double joint_keep = 0, joint_bar = 0;
    int joint_side = 0, joint_every = 1;
    std::string joint_lead;
    // jointcost KEEP BAR1 BAR2 [TRAIT [VIEWS]]: of the worlds that pass `seq`, the share KEEP with the best joint cost
    // score of the first VIEWS plain views + TRAIT x the sequences' sum (CudaSeq::joint, core/gpu/cudaseq.h)
    double cost_keep = 0, cost_bar1 = 0, cost_bar2 = 0, cost_trait = 1;
    int cost_views = 4;
    // before the tables: the share of the gated worlds kept by their gradient sequences (core/seqstat.hpp; 0: no such screen)
    double seq_keep = 0, seq_keep2 = 0, seq_way = 0;
    bool seq_quick = false;
    int seq_every = 1, seq_exact = 4;
    // what else an octave's gradient sequence says for a large patch: ALPHA x the half variance of the octave blurred
    // by BLUR quarts, both stacks, added to the sequences' sum and to the worth (negative: a channel that has to stay
    // in a band)
    struct Trait {
        Channel channel;
        int octave;
        double alpha, blur;
    };
    std::vector<Trait> traits, seqtraits;
    // take N: worlds whose places are looked at and flooded together (a pass of floods lasts as long as its longest
    // one: few floods a world want many worlds)
    int take = 16;
    // hold STEP [SECONDS [MANY]]: the floods after the first one with a step under STEP wait with the last ones for a
    // full pass (MANY of them), so long at most
    int hold = 8, hold_many = 256;
    double hold_wait = 4;
    // joint2 KEEP, jointterm .., jointtrait ..: of the worlds that pass `joint`, the share KEEP with the best joint
    // worth of these terms (more octaves: dearer, but few worlds get there)
    double joint2_keep = 0;
    std::vector<Term> joint2_terms;
    std::vector<Trait> joint2_traits;
    // the worth's own terms (none: the coarse ones); the channel that may take either sign (-1: none)
    std::vector<Term> worth_terms;
    int worth_either = -1;
    // the terms the worth is taken of; flip: with the either-sign channel turned round
    std::vector<Term> worth_scores(bool flip = false) const {
        std::vector<Term> v = worth_terms.empty() ? coarse : worth_terms;
        if (flip)
            for (auto &t : v)
                if (int(t.channel) == worth_either) t.coef = -t.coef;
        return v;
    }
    // the world's worth: mean exp(tilt a) mean exp(tilt b) (tilt 0: no screen)
    double worth_tilt = 0, worth_min = 0, worth_keep = 0, worth_bar1 = 0, worth_bar2 = 0;
    int worth_sub = 1, worth_seq = 0;
    // the phase-sum gate: sum over its layers and both stacks of WEIGHT |phase - CENTRE| <= limit (after the windows)
    struct SumLayer {
        Channel channel;
        int octave;
        double weight;
    };
    // (sq: of the distances squared, 'phasesum2')
    std::vector<SumLayer> phasesum;
    double phasesum_limit = 0;
    bool phasesum_sq = false;
    // the limit on the sum of |WEIGHT| x the distance to the wanted phase
    double phasesum_room() const {
        double r = phasesum_limit;
        for (const auto &l : phasesum)
            if (l.weight < 0) r -= l.weight;
        return r;
    }
    // no look at a site whose scan score is under the first, nor at a world whose best one is under the second
    double floor_place = -1e9, floor_world = -1e9;
    // A's top fraction; places kept, one per bucket^2 quarts
    int stacks = 1;
    double scan_fa = 0.01;
    int places = 512, bucket = 1024;
    // the fine score on a grid around each place; sites kept
    int fine_step = 64, fine_half = 2, sites = 96;
    // the card's look at each site (0: none)
    int share_step = 0, share_half = 0, share_top = 0;
    double share_min = 0, order = 0, order_min = -1e30;
    int look = 0;
    // sift K LEAST A BAR: of the places by the look, only those with count + K x scan score >= LEAST are flooded, and
    // after the first flood only those go on with that value + A ln(its area in M + .5) >= BAR; A 0: off
    double sift_k = 0, sift_least = 0, sift_a = 0, sift_bar = 0;
    // coarse floods at every site in place of the looks (0: none)
    int spread_step = 0, spread_mul = 3, spread_least = 2, spread_top = 32;
    double spread_min = 0;
    float spread_w = 1;
    void set_spread(std::string v) {
        for (auto &c : v)
            if (c == ':') c = ' ';
        spread_step = 0;
        std::istringstream in(v);
        in >> spread_step >> spread_mul >> spread_least >> spread_top >> spread_min;
        std::string o;
        while (in >> o)
            if (o.rfind("w=", 0) == 0) spread_w = std::stof(o.substr(2));
    } // STEP MUL LEAST TOP MIN [w=F]
    // the first look and the order of the floods by the soft area (CudaFlood::soft) in place of counts; 0: none
    // line softlast CUT STEP N M: after the full look the soft area once more, now around the target cell the flood
    // would start from, with all points within N steps and every second one out to M; the floods go by this one. Line
    // softcount W: by the soft area (this or the first) + W x the share of target cells in the full look
    int soft_cut = 0, soft_step = 0, soft_rad = 0;
    double soft_min = 0;
    int soft_keep = 0, soft_cut1 = 0, soft_rad1 = 0;
    double soft_shift = 0, soft_count = 0;
    int last_cut = 0, last_step = 0, last_n = 0, last_m = 0;
    void set_last(std::string v) {
        for (auto &c : v)
            if (c == ':') c = ' ';
        last_step = 0;
        std::istringstream in(v);
        in >> last_cut >> last_step >> last_n >> last_m;
    }
    // soft3 CUT STEP RAD MIN: a third pass of the soft area on what the second leaves, before the full look, with finer
    // octaves and more points; places under MIN (a share of its disc) are dropped, the look and the floods go by it
    int soft3_cut = 0, soft3_step = 0, soft3_rad = 0;
    double soft3_min = 0;
    // cheap looks before it: a site goes on with `least` or more target cells of (2 half + 1)^2
    struct Peek {
        int step, half, least;
    };
    std::vector<Peek> peeks;
    void set_peeks(const std::string &v) { // STEP:HALF:LEAST[/STEP:HALF:LEAST ...]; 0: none
        peeks.clear();
        std::istringstream in(v);
        std::string one;
        while (std::getline(in, one, '/')) {
            Peek q{0, 0, 0};
            char c;
            std::istringstream w(one);
            if (w >> q.step >> c >> q.half >> c >> q.least && q.step > 0) peeks.push_back(q);
        }
    }
    int probe_step = 16, probe_rings = 4; // a target cell near the site
    // N samples in squares of radius R (and R2): hit fractions summed
    int density_r = 0, density_r2 = 0, density_n = 0;
    double density_min = 0;
    int scan_stride = 1; // the scan takes every stride-th A cell in each direction
    struct Band {
        Channel channel;
        double centre, half;
        bool abs = false;
    };
    // band biomes: the scan aims at the band's middle where it is flat
    std::vector<Band> bands;
    double band_r = 0;
    struct View {
        double centre, width;
        int abs = 0, slope = 0;
        std::vector<Term> terms;
        bool fd = false, move = false;
    };
    double pair_move = 1;
    std::vector<View> views;
    // a cheap test of the scan's pairs (core/gpu/boxpairs.cuh): the most a view alone may cost, the most an energy may be
    double box_tau = 0, box_below = 0;
    int rescan_pairs = 0, rescan_mid = 0;
    double rescan_weight = 4, rescan_radius = 250;
    struct RescanBand {
        Channel channel;
        int first, last;
        double lo, hi, width;
    };
    std::vector<RescanBand> rescan_bands;
    double points_sigma = 0;
    struct PView {
        char kind;
        double centre, width, off;
        std::vector<double> a;
    };
    std::vector<PView> pviews; // (core/gpu/points.cuh)
                               // the pairs the views keep, scored again by an area (core/gpu/rescan.cuh)
    // the lean scan (core/gpu/leanscan.cuh): the bound on a place's cost over its leading views, over all; how far over
    // the second one a pair's own place may be; the leading views repeat within so many cells; slope views lead too;
    // how far apart (of a cell) the cells of a pair may be
    double lean1 = 0, lean2 = 0, lean_slack = 6, lean_meet = .75;
    int lean_cells = 512, lean_slopes = 0;
    void set_lean(const std::string &v) {
        double a[6] = {0, 0, lean_slack, double(lean_cells), double(lean_slopes), lean_meet};
        std::stringstream s(v);
        std::string t;
        for (int i = 0; i < 6 && std::getline(s, t, ':'); i++) a[i] = std::stod(t);
        lean_meet = a[5];
        lean1 = a[0];
        lean2 = a[1];
        lean_slack = a[2];
        lean_cells = int(a[3]);
        lean_slopes = int(a[4]);
    }
    std::vector<Band> ideals; // the scan's ideal climate (half: the width)
    int64_t radius = 7499996; // quarts (the world border; unbounded: larger)
    // zone stage: around each site, the region where CHANNEL is past VALUE, flooded at zone_step (after a coarser look
    // at zone_pre_step needing zone_pre_frac of the minimum); zones of zone_min (M blocks2) or more give flood starts on
    // the target every zone_starts samples
    Channel zone_channel = Temperature;
    bool zone_ge = true;
    double zone_value = 0, zone_min = 0, zone_pre_frac = 0.8;
    int zone_step = 0, zone_pre_step = 0, zone_window = 32000, zone_starts = 4;

    static bool cmp(const std::string &op) {
        if (op == "<=") return true;
        if (op == ">=") return false;
        throw std::runtime_error("expected <= or >=, got " + op);
    }
    void line(const std::string &raw) {
        std::string l = raw.substr(0, raw.find('#'));
        std::istringstream in(l);
        std::string k;
        if (!(in >> k)) return;
        if (k == "target") {
            std::string b;
            in >> b;
            biome = biome_id(b);
            if (biome < 0) throw std::runtime_error("unknown biome " + b);
        } else if (k == "world") {
            std::string w;
            in >> w;
            world = w == "lb" ? LB : SB;
            gate.world = world;
        } else if (k == "region") in >> region;
        else if (k == "y") in >> y;
        else if (k == "seeds") {
            std::string s;
            in >> s;
            scheme = scheme_of(s);
        } else if (k == "gate") {
            std::string c;
            int o;
            double centre, half;
            in >> c >> o >> centre >> half;
            gate.world = world;
            gate.add(channel_of(c), o, centre, half);
        } else if (k == "cut") {
            CutSpec cs;
            std::string c, octs, op;
            in >> c >> octs >> op >> cs.value;
            cs.channel = channel_of(c);
            cs.le = cmp(op);
            std::stringstream os(octs);
            std::string o;
            while (std::getline(os, o, ',')) cs.octaves.push_back(std::stoi(o));
            bool first = false;
            std::string opt;
            while (in >> opt)
                if (opt.rfind("skip=", 0) == 0) cs.skip = std::stod(opt.substr(5));
                else if (opt.rfind("first=", 0) == 0) {
                    cs.first = std::stod(opt.substr(6));
                    first = true;
                } else if (opt.rfind("ring=", 0) == 0) {
                    std::stringstream rs(opt.substr(5));
                    std::string r;
                    while (std::getline(rs, r, ',')) {
                        const double R = std::stod(r), w = std::stod(r.substr(r.find(':') + 1)), turn = cs.ring.empty() ? 0. : .5;
                        for (int d = 0; d < 8; d++)
                            cs.ring.push_back({R * std::cos((d + turn) * M_PI / 4), R * std::sin((d + turn) * M_PI / 4), w / 8});
                    }
                }
            if (!cs.ring.empty() && (cs.ring.size() > 16 || cs.octaves.size() != 1 || !first))
                throw std::runtime_error(
                    "cut CHANNEL OCTAVE <=|>= VALUE ring=R:W[,R:W] first=V, one octave, at most two rings: " + raw);
            cuts.push_back(cs);
        } else if (k == "origin") {
            OriginCond oc;
            std::string c, op;
            in >> c >> op >> oc.value;
            oc.channel = channel_of(c);
            oc.le = cmp(op);
            conds.push_back(oc);
        } else if (k == "look") {
            LookSpec l;
            std::string c, st, op;
            in >> c >> l.radius >> st >> op >> l.value;
            l.channel = channel_of(c);
            l.le = cmp(op);
            l.stat = st == "mean" ? 0 : st == "min" ? 1 : st == "max" ? 2 : -1;
            if (l.stat < 0 || l.radius <= 0 || looks.size() == 6)
                throw std::runtime_error("look CHANNEL R mean|min|max <=|>= VALUE, at most 6: " + raw);
            looks.push_back(l);
        }
        // phasecost LIMIT CHANNEL OCTAVE CENTRE WEIGHT [CHANNEL OCTAVE CENTRE WEIGHT ...]
        else if (k == "phasecost") {
            double v = 0;
            in >> v;
            phasecost_limit = std::min(phasecost_limit, v);
            std::string c;
            PhaseCost t;
            while (in >> c >> t.octave >> t.centre >> t.weight) {
                t.channel = channel_of(c);
                phasecost.push_back(t);
                if (region != "origin" && t.centre != 0 && t.centre != .5)
                    throw std::runtime_error("phasecost: a whole-world profile takes the centres 0 and .5 only: " + raw);
            }
            if (phasecost.empty() || phasecost.size() > 16)
                throw std::runtime_error("phasecost LIMIT CHANNEL OCTAVE CENTRE WEIGHT .., at most 16 octaves: " + raw);
        }
        // gatecost LIMIT CHANNEL OCTAVE CENTRE WEIGHT [..] (CENTRE 0 or .5): phasecost's sum, but the gate itself takes
        // it, a term at a time with an early way out
        else if (k == "gatecost") {
            double v = 0;
            in >> v;
            gatecost_limit = std::min(gatecost_limit, v);
            std::string c;
            PhaseCost t;
            while (in >> c >> t.octave >> t.centre >> t.weight) {
                t.channel = channel_of(c);
                gatecost.push_back(t);
                if ((t.centre != 0 && t.centre != .5) || t.weight <= 0)
                    throw std::runtime_error("gatecost: centres 0 and .5 and weights over 0 only: " + raw);
            }
            if (gatecost.empty() || gatecost.size() > 12 || region != "origin")
                throw std::runtime_error(
                    "gatecost LIMIT CHANNEL OCTAVE CENTRE WEIGHT .., at most 12 octaves, (0, 0) profiles only: " + raw);
        }
        // gatesteps HALF LIMIT1 LIMIT2: the phasecost line as the gate: the first stack's phase of its first octave
        // within HALF of its centre, the cost so far at most LIMIT1 after that octave, LIMIT2 after the second one (of
        // another noise), then the line's own. The `gate` lines serve where the card cannot (another scheme): windows
        // that hold all of it
        else if (k == "gatesteps") {
            in >> step_half >> step_limit[0] >> step_limit[1];
            if (!(step_half > 0 && step_half <= .5) || step_limit[0] <= 0 || step_limit[1] <= 0 || phasecost.size() < 2 ||
                region != "origin")
                throw std::runtime_error("gatesteps HALF LIMIT1 LIMIT2, after the phasecost line, (0, 0) profiles only: " + raw);
        }
        // areagrid STEP REACH [diag] <= LIMIT: the points; S from the y-phases alone (and the phasecost line's terms)
        // at most LIMIT
        else if (k == "areagrid") {
            std::string op;
            in >> area_grid.step >> area_grid.reach >> op;
            if (op == "diag") {
                area_grid.diag = true;
                in >> op;
            }
            double v = 0;
            in >> v;
            phasecost_limit = std::min(phasecost_limit, v);
            if (!cmp(op) || area_grid.step <= 0 || area_grid.points().size() > 128 || area_grid.reach > 127 * area_grid.step)
                throw std::runtime_error("areagrid STEP REACH [diag] <= LIMIT, at most 128 points: " + raw);
        }
        // the area lines' octaves blurred so (a Gaussian's sigma) at the grid's points
        else if (k == "areablur") {
            in >> area_grid.blur;
            if (area_grid.blur <= 0) throw std::runtime_error("areablur QUARTS: " + raw);
        } else if (k == "areachannel") { // areachannel CHANNEL CENTRE WIDTH [abs]
            AreaChannel c;
            std::string n, a;
            in >> n >> c.centre >> c.width >> a;
            c.channel = channel_of(n);
            c.abs = a == "abs";
            for (const auto &o : area_channels)
                if (o.channel == c.channel) throw std::runtime_error("a channel twice: " + raw);
            if (c.width <= 0) throw std::runtime_error("areachannel CHANNEL CENTRE WIDTH [abs]: " + raw);
            area_channels.push_back(c);
        } else if (k == "area") { // area CHANNEL OCTAVE <= LIMIT1 LIMIT2
            AreaStep s;
            std::string n, op;
            in >> n >> s.octave >> op >> s.limit[0] >> s.limit[1];
            s.ch = -1;
            for (size_t i = 0; i < area_channels.size(); i++)
                if (area_channels[i].channel == channel_of(n)) s.ch = int(i);
            if (s.ch < 0 || !cmp(op) || !in || areas.size() == 10 ||
                OctavePlan(CONFIGS[world][channel_of(n)]).index_of(s.octave) < 0)
                throw std::runtime_error(
                    "area CHANNEL OCTAVE <= LIMIT1 LIMIT2, after the channel's areachannel line, at most 10: " + raw);
            areas.push_back(s);
        }
        // disc CHANNEL OCT[,OCT..] CENTRE WIDTH R:N[,R:N..] [abs] <= LIMIT [z=2] [var=W]: N points on each circle of R
        // quarts around the origin (0:1 the origin)
        else if (k == "disc") {
            DiscSpec d;
            std::string c, octs, rings, op, a;
            in >> c >> octs >> d.centre >> d.width >> rings >> op;
            d.channel = channel_of(c);
            d.text = rings;
            if (op == "abs") {
                d.abs = true;
                in >> op;
            }
            in >> d.limit;
            std::stringstream os(octs);
            while (std::getline(os, a, ',')) d.octaves.push_back(std::stoi(a));
            // R:g: one mean, weighed by a Gaussian of R quarts around the origin (gauss_octave)
            if (rings.size() > 2 && rings.substr(rings.size() - 2) == ":g") {
                d.blur = std::stod(rings);
                d.points = {{0., 0.}};
                if (d.blur <= 0) throw std::runtime_error("disc R:g: " + raw);
            }
            std::stringstream rs(d.blur > 0 ? "" : rings);
            while (std::getline(rs, a, ',')) {
                const double r = std::stod(a);
                const int n = a.find(':') == std::string::npos ? 8 : std::stoi(a.substr(a.find(':') + 1));
                for (int i = 0; i < n; i++) {
                    const double t = 2 * M_PI * i / n;
                    d.points.push_back({r * std::cos(t), r * std::sin(t)});
                }
            }
            while (in >> a)
                if (a.rfind("z=", 0) == 0) d.z = std::stod(a.substr(2));
                else if (a.rfind("var=", 0) == 0) d.var = std::stod(a.substr(4));
            if (d.var > 0 && (d.points.size() % 8 || d.points.size() > 24))
                throw std::runtime_error("disc with var=: 8, 16 or 24 points: " + raw);
            if (!cmp(op) || d.points.empty() || d.points.size() > 32 || d.octaves.empty() || d.octaves.size() > 4 ||
                d.width <= 0 || discs.size() == 8)
                throw std::runtime_error(
                    "disc CHANNEL OCT,.. CENTRE WIDTH R:N,.. [abs] <= LIMIT, at most 4 octaves, 32 points, 8 lines: " + raw);
            discs.push_back(d);
        } else if (k == "count") { // count STEP K OCT N:M[,N:M..] [w=W]
            std::string l, w;
            in >> count.step >> count.half >> count.lowpass >> l >> w;
            count.wscale = w.rfind("w=", 0) == 0 ? std::stof(w.substr(2)) : 1.f;
            for (char &c : l)
                if (c == ',') c = ' ';
            std::istringstream q(l);
            std::string e;
            int last = 0;
            count.checks.clear();
            while (q >> e) {
                int n = 0, m = 0;
                if (sscanf(e.c_str(), "%d:%d", &n, &m) != 2 || n <= last)
                    throw std::runtime_error("count STEP K OCT N:M,N:M.. with N growing: " + raw);
                last = n;
                count.checks.push_back({n, m});
            }
            if (count.step < 1 || count.half < 1 || count.half > 16 || count.checks.empty() || count.checks.size() > 10 ||
                last > (2 * count.half + 1) * (2 * count.half + 1))
                throw std::runtime_error("count STEP K OCT N:M[,N:M..], K at most 16, at most 10 checks: " + raw);
        } else if (k == "flood") {
            FloodSpec f;
            std::string a;
            in >> f.step;
            std::vector<std::string> rest;
            while (in >> a) rest.push_back(a);
            for (auto &r : rest) {
                if (r == "conn8") f.conn8 = true;
                else if (r.rfind("lowpass=", 0) == 0) f.lowpass = std::stoi(r.substr(8));
                else if (r.rfind("w=", 0) == 0) f.wscale = std::stof(r.substr(2));
                else if (r.rfind("near=", 0) == 0) f.near = std::stoi(r.substr(5));
                else if (r == "contour") f.contour = 1;
                else if (r == "mean") f.mean = 1;
                else if (r.rfind("starts=", 0) == 0) f.starts = std::stoi(r.substr(7));
                else if (r.rfind("contour=", 0) == 0) f.contour = std::stoi(r.substr(8));
                else f.next = std::stod(r);
            }
            if (f.contour > 1) {
                const int q = f.contour / std::max(1, f.step);
                if (floods.size() > 1 || (floods.size() == 1 && !(floods[0].contour > 1 && f.step == 8)) ||
                    (f.step != 8 && f.step != 16) || f.contour != q * f.step || (q != 2 && q != 4 && q != 8) || f.near < 0 ||
                    f.near > 24)
                    throw std::runtime_error(
                        "flood STEP contour=MASK [near=N] [lowpass=L] NEXT: the first flood (STEP 16 or 8), or a second one at step 8 after such a first; MASK 2, 4 or 8 times STEP, N at most 24: " +
                        raw);
                if (f.lowpass == 99) {
                    f.lowpass = 0;
                    while ((1 << -f.lowpass) < f.contour) f.lowpass--;
                }
            }
            floods.push_back(f);
        } else if (k == "candidate") in >> candidate;
        else if (k == "coarse" || k == "fine") {
            std::string c, opt;
            Term t;
            in >> c >> t.octave >> t.coef;
            t.channel = channel_of(c);
            while (in >> opt)
                if (opt.rfind("blur=", 0) == 0) t.blur = std::stod(opt.substr(5));
            (k == "coarse" ? coarse : fine).push_back(t);
        }
        // (phasesum2: the distances squared, WEIGHT > 0)
        else if (k == "phasesum" || k == "phasesum2") {
            // phasesum LIMIT CHANNEL OCTAVE WEIGHT [CHANNEL OCTAVE WEIGHT ...]: the windows it implies are added
            phasesum_sq = k == "phasesum2";
            // (WEIGHT < 0: the phase should be near 0; |v - .5| = .5 - the distance to 0)
            in >> phasesum_limit;
            std::string c;
            SumLayer l;
            gate.world = world;
            while (in >> c >> l.octave >> l.weight) {
                l.channel = channel_of(c);
                phasesum.push_back(l);
            }
            for (const auto &q : phasesum) {
                if (phasesum_sq && q.weight <= 0) throw std::runtime_error("phasesum2: weights over 0 only: " + raw);
                gate.add(
                    q.channel, q.octave, q.weight > 0 ? 0.5 : 0.0,
                    std::min(0.5, phasesum_sq ? std::sqrt(phasesum_limit / q.weight) : phasesum_room() / std::fabs(q.weight)));
            }
        } else if (k == "table") {
            in >> table_r >> table_rb;
            std::string opt;
            while (in >> opt)
                if (opt.rfind("blur=", 0) == 0) blur = std::stod(opt.substr(5));
                else if (opt == "exact") exact_blur = true;
                else if (opt.rfind("screens=", 0) == 0) {
                    screen_r = std::stoi(opt.substr(8));
                    screen_rb = std::stoi(opt.substr(opt.find(':') + 1));
                }
        } else if (k == "amp") {
            in >> amp;
            std::string opt;
            while (in >> opt) {
                if (opt.rfind("terms=", 0) == 0) amp_terms = std::stoi(opt.substr(6));
                else if (opt.rfind("sub=", 0) == 0) amp_sub = std::stoi(opt.substr(4));
                else if (opt.rfind("margin=", 0) == 0) amp_margin = std::stod(opt.substr(7));
            }
        } else if (k == "worth") {
            in >> worth_tilt >> worth_min;
            std::string opt;
            while (in >> opt)
                if (opt.rfind("sub=", 0) == 0) worth_sub = std::stoi(opt.substr(4));
                else if (opt == "seq") worth_seq = 1;
                else if (opt.rfind("keep=", 0) == 0) worth_keep = std::stod(opt.substr(5));
                else if (opt.rfind("peaks=", 0) == 0) set_peaks(opt.substr(6));
                else if (opt.rfind("first=", 0) == 0) set_first(opt.substr(6));
        } else if (k == "worthterm") {
            std::string c, o;
            Term t;
            in >> c >> t.octave >> t.coef >> o;
            t.channel = channel_of(c);
            if (o.rfind("blur=", 0) != 0) throw std::runtime_error("worthterm CHANNEL OCTAVE TILT blur=QUARTS [either]");
            t.blur = std::stod(o.substr(5));
            t.exact = true;
            if (in >> o) {
                if (o != "either") throw std::runtime_error("worthterm: " + o);
                worth_either = int(t.channel);
            }
            worth_terms.push_back(t);
        } else if (k == "trait" || k == "seqtrait") {
            std::string c, o;
            Trait t;
            in >> c >> t.octave >> t.alpha >> o;
            t.channel = channel_of(c);
            if (o.rfind("blur=", 0) != 0) throw std::runtime_error("trait CHANNEL OCTAVE ALPHA blur=QUARTS");
            t.blur = std::stod(o.substr(5));
            (k == "trait" ? traits : seqtraits).push_back(t);
        } else if (k == "joint") {
            in >> joint_keep;
            std::string o;
            while (in >> o) joint_option(o);
        } else if (k == "take") {
            in >> take;
            take = std::clamp(take, 1, 256);
        } else if (k == "hold") {
            in >> hold;
            double w;
            int n;
            if (in >> w) hold_wait = w;
            if (in >> n) hold_many = std::max(1, n);
        } else if (k == "joint2") in >> joint2_keep;
        else if (k == "jointterm") {
            std::string c, o;
            Term t;
            in >> c >> t.octave >> t.coef >> o;
            t.channel = channel_of(c);
            if (o.rfind("blur=", 0) != 0) throw std::runtime_error("jointterm CHANNEL OCTAVE TILT blur=QUARTS");
            t.blur = std::stod(o.substr(5));
            t.exact = true;
            joint2_terms.push_back(t);
        } else if (k == "jointtrait") {
            std::string c, o;
            Trait t;
            in >> c >> t.octave >> t.alpha >> o;
            t.channel = channel_of(c);
            if (o.rfind("blur=", 0) != 0) throw std::runtime_error("jointtrait CHANNEL OCTAVE ALPHA blur=QUARTS");
            t.blur = std::stod(o.substr(5));
            joint2_traits.push_back(t);
        } else if (k == "jointcost") {
            in >> cost_keep >> cost_bar1 >> cost_bar2;
            double v;
            int n;
            if (in >> v) {
                cost_trait = v;
                if (in >> n) cost_views = n;
            }
        } else if (k == "seq") {
            in >> seq_keep;
            seq_keep2 = 0;
            for (std::string o; in >> o;) {
                if (o == "quick") seq_quick = true;
                else if (o.rfind("way=", 0) == 0) seq_way = std::stod(o.substr(4));
                else if (o.rfind("every=", 0) == 0) seq_every = std::stoi(o.substr(6));
                else if (o.rfind("exact=", 0) == 0) seq_exact = std::stoi(o.substr(6));
                else seq_keep2 = std::stod(o);
            }
        } else if (k == "stacks") in >> stacks;
        else if (k == "floor") {
            in >> floor_place;
            double w;
            if (in >> w) floor_world = w;
        } else if (k == "scan") {
            in >> scan_fa >> places >> bucket;
            std::string opt;
            while (in >> opt)
                if (opt.rfind("stride=", 0) == 0) scan_stride = std::stoi(opt.substr(7));
        } else if (k == "sites") in >> fine_step >> fine_half >> sites;
        else if (k == "band") {
            std::string c;
            Band b;
            in >> c >> b.centre >> b.half;
            b.channel = channel_of(c);
            bands.push_back(b);
        } else if (k == "lean") {
            std::string v;
            in >> v;
            set_lean(v);
        } else if (k == "view") {
            View v;
            in >> v.centre >> v.width;
            std::string o;
            if (in >> o) {
                v.abs = o == "abs";
                v.slope = o == "slope" ? 1 : o == "curve" ? 2 : o == "energy" ? 3 : 0;
                while ((v.slope == 1 || v.slope == 2) && in >> o) {
                    if (o == "fd") v.fd = true;
                    else if (o == "move") v.move = true;
                }
            }
            views.push_back(v);
        } else if (k == "viewterm") {
            std::string c, opt;
            Term t;
            in >> c >> t.octave >> t.coef;
            t.channel = channel_of(c);
            while (in >> opt)
                if (opt.rfind("blur=", 0) == 0) t.blur = std::stod(opt.substr(5));
            t.exact = t.blur > 0;
            if (views.empty()) { throw std::runtime_error("viewterm before any view"); }
            views.back().terms.push_back(t);
        } else if (k == "viewbox") in >> box_tau >> box_below;
        else if (k == "points") in >> points_sigma;
        else if (k == "pview") {
            std::string c;
            PView v;
            in >> c >> v.centre >> v.width >> v.off;
            v.kind = c.empty() ? '?' : c[0];
            double x;
            while (in >> x) v.a.push_back(x);
            if ((v.kind != 's' && v.kind != 'v' && v.kind != 'q') || v.a.size() != (v.kind == 's' ? 9 : 3))
                throw std::runtime_error("pview s|v|q CENTRE WIDTH OFF and 9 (s) or 3 weights");
            pviews.push_back(v);
        } else if (k == "rescan") {
            in >> rescan_pairs >> rescan_weight >> rescan_radius;
            int m;
            if (in >> m) rescan_mid = m;
        } else if (k == "rescanband") {
            std::string c;
            RescanBand b;
            in >> c >> b.first >> b.last >> b.lo >> b.hi >> b.width;
            if (!in) throw std::runtime_error("rescanband CHANNEL FIRST LAST LO HI WIDTH");
            b.channel = channel_of(c);
            rescan_bands.push_back(b);
        } else if (k == "ideal") {
            std::string c;
            Band b;
            in >> c >> b.centre >> b.half;
            b.channel = channel_of(c);
            std::string o;
            if (in >> o) b.abs = o == "abs";
            ideals.push_back(b);
        } else if (k == "bandslope") in >> band_r;
        else if (k == "probe") in >> probe_step >> probe_rings;
        else if (k == "density") {
            in >> density_r >> density_n >> density_min;
            int r2;
            if (in >> r2) density_r2 = r2;
        } else if (k == "order") {
            in >> order;
            double m;
            if (in >> m) order_min = m;
        } else if (k == "softcount") in >> soft_count;
        else if (k == "softlast") {
            std::string v;
            std::getline(in, v);
            set_last(v);
        } else if (k == "sift") in >> sift_k >> sift_least >> sift_a >> sift_bar;
        else if (k == "share") {
            in >> share_step >> share_half >> share_min >> share_top;
            int l;
            if (in >> l) look = l;
        } else if (k == "spread") {
            std::string v;
            std::getline(in, v);
            set_spread(v);
        } else if (k == "soft3") in >> soft3_cut >> soft3_step >> soft3_rad >> soft3_min;
        else if (k == "soft") {
            in >> soft_cut >> soft_step >> soft_rad;
            double m;
            int n;
            if (in >> m) {
                soft_min = m;
                if (in >> n) {
                    soft_keep = n;
                    if (in >> n) soft_cut1 = n;
                    if (in >> n) soft_rad1 = n;
                    double g;
                    if (in >> g) soft_shift = g;
                }
            }
        } else if (k == "peek") {
            Peek q{0, 0, 0};
            in >> q.step >> q.half >> q.least;
            if (q.step > 0) peeks.push_back(q);
        } else if (k == "radius") in >> radius;
        // zone CHANNEL >=|<= VALUE STEP MIN [pre=STEP:FRAC] [window=Q] [starts=K]
        else if (k == "zone") {
            std::string c, op, opt;
            in >> c >> op >> zone_value >> zone_step >> zone_min;
            zone_channel = channel_of(c);
            zone_ge = !cmp(op);
            while (in >> opt) {
                if (opt.rfind("pre=", 0) == 0) {
                    const auto colon = opt.find(':');
                    zone_pre_step = std::stoi(opt.substr(4, colon - 4));
                    if (colon != std::string::npos) zone_pre_frac = std::stod(opt.substr(colon + 1));
                } else if (opt.rfind("window=", 0) == 0) zone_window = std::stoi(opt.substr(7));
                else if (opt.rfind("starts=", 0) == 0) zone_starts = std::stoi(opt.substr(7));
            }
        } else if (k == "window") in >> window;
        else if (k == "ring") in >> ring_r >> ring_k >> ring_m;
        else if (k == "zoom") {
            std::string z;
            in >> z;
            zoom = z != "off" && z != "0";
        } else if (k == "cascade") {
            std::string z;
            in >> z;
            cascade = z == "on" || z == "1";
        } else throw std::runtime_error("unknown directive " + k);
    }
    // key=value overrides from the command line: candidate, window, zoom, seeds, flood.N (the N-th flood's NEXT),
    // gate.N (the N-th layer's HALF), cut.N (the N-th cut's VALUE)
    bool set(const std::string &kv) {
        const auto e = kv.find('=');
        if (e == std::string::npos) return false;
        const std::string k = kv.substr(0, e), v = kv.substr(e + 1);
        auto num = [&](const std::string &p) { return std::stoi(k.substr(p.size())); };
        if (k == "candidate") candidate = std::stod(v);
        else if (k == "window") window = std::stoi(v);
        else if (k == "ring") {
            const auto c1 = v.find(':'), c2 = v.rfind(':');
            ring_r = std::stoi(v.substr(0, c1));
            ring_k = std::stoi(v.substr(c1 + 1, c2 - c1 - 1));
            ring_m = std::stoi(v.substr(c2 + 1));
        }                        // ring=R:K:M
        else if (k == "share") { // share=STEP:HALF:MIN:TOP (share=0: none)
            std::string t = v;
            for (auto &ch : t)
                if (ch == ':') ch = ' ';
            share_step = share_half = share_top = 0;
            share_min = 0;
            std::istringstream in(t);
            in >> share_step >> share_half >> share_min >> share_top;
        } else if (k == "top") share_top = std::stoi(v);
        else if (k == "sharemin") share_min = std::stod(v);
        else if (k == "look") look = std::stoi(v);
        else if (k == "soft3") {
            std::string t = v;
            for (auto &ch : t)
                if (ch == ':') ch = ' ';
            std::istringstream in(t);
            soft3_cut = soft3_step = soft3_rad = 0;
            soft3_min = 0;
            in >> soft3_cut >> soft3_step >> soft3_rad >> soft3_min;
        } else if (k == "soft") {
            std::string t = v;
            for (auto &ch : t)
                if (ch == ':') ch = ' ';
            soft_cut = soft_step = soft_rad = 0;
            soft_min = 0;
            soft_keep = 0;
            soft_shift = 0;
            std::istringstream in(t);
            in >> soft_cut >> soft_step >> soft_rad;
            double m;
            int n;
            if (in >> m) {
                soft_min = m;
                if (in >> n) {
                    soft_keep = n;
                    if (in >> n) soft_cut1 = n;
                    if (in >> n) soft_rad1 = n;
                    double g;
                    if (in >> g) soft_shift = g;
                }
            }
        } else if (k == "peek") set_peeks(v);
        else if (k == "spread") set_spread(v);
        else if (k == "order") order = std::stod(v);
        else if (k == "ordermin") order_min = std::stod(v);
        else if (k == "softcount") soft_count = std::stod(v);
        else if (k == "softlast") set_last(v);
        else if (k == "sift") {
            std::string w = v;
            for (char &c : w)
                if (c == ':') c = ' ';
            std::istringstream in(w);
            in >> sift_k >> sift_least >> sift_a >> sift_bar;
        } else if (k == "widths") {
            for (auto &b : ideals) b.half *= std::stod(v);
            for (auto &b : views) b.width *= std::stod(v);
        } // every ideal's width times this
        else if (k == "views") {
            if (v == "0") views.clear();
        } else if (k == "lean") set_lean(v);
        else if (k == "bucket") bucket = std::stoi(v);
        else if (k == "stacks") stacks = std::stoi(v);
        else if (k == "viewbox") {
            std::string t = v;
            for (auto &ch : t)
                if (ch == ':') ch = ' ';
            std::istringstream in(t);
            in >> box_tau >> box_below;
        } else if (k == "rescan") {
            std::string t = v;
            for (auto &ch : t)
                if (ch == ':') ch = ' ';
            std::istringstream in(t);
            in >> rescan_pairs >> rescan_weight >> rescan_radius;
            int m;
            if (in >> m) rescan_mid = m;
        } else if (k.rfind("rescanband.", 0) == 0) {
            std::string t = v;
            for (auto &ch : t)
                if (ch == ':') ch = ' ';
            std::istringstream in(t);
            auto &b = rescan_bands.at(std::stoul(k.substr(11)));
            in >> b.lo >> b.hi >> b.width;
        } else if (k == "floor") {
            floor_place = std::stod(v);
            const size_t c = v.find(':');
            floor_world = c == std::string::npos ? -1e9 : std::stod(v.substr(c + 1));
        } else if (k == "sitegrid") {
            fine_step = std::stoi(v);
            fine_half = std::stoi(v.substr(v.find(':') + 1));
        } // sitegrid=STEP:HALF
        else if (k == "table") {
            screen_r = int(screen(0));
            screen_rb = int(screen(1));
            table_r = std::stoi(v);
            table_rb = std::stoi(v.substr(v.find(':') + 1));
        } // table=R:RB
        else if (k == "stride")
            scan_stride = std::stoi(v);
        // one blur (quarts) for every coarse term
        else if (k == "blurall") {
            for (auto &t : coarse) t.blur = std::stod(v);
        } else if (k == "zoom") zoom = v != "off" && v != "0";
        else if (k == "cascade") cascade = v == "on" || v == "1";
        else if (k == "seeds") scheme = scheme_of(v);
        // ladder=STEP[c][wF]:NEXT/...: these floods in place of the profile's (c: conn8, wF: the weirdness times F, r:
        // contour, lK: lowpass=-K, sK: starts=K, nK: near=K)
        else if (k == "ladder") {
            floods.clear();
            std::istringstream in(v);
            std::string r;
            while (std::getline(in, r, '/')) {
                FloodSpec f;
                size_t at = 0;
                f.step = std::stoi(r, &at);
                for (; at < r.size() && r[at] != ':'; at++) {
                    size_t n = 0;
                    if (r[at] == 'c') f.conn8 = true;
                    else if (r[at] == 'r') f.contour = 1;
                    else if (r[at] == 'n') {
                        f.near = std::stoi(r.substr(at + 1), &n);
                        at += n;
                    } else if (r[at] == 's') {
                        f.starts = std::stoi(r.substr(at + 1), &n);
                        at += n;
                    } else if (r[at] == 'w') {
                        f.wscale = std::stof(r.substr(at + 1), &n);
                        at += n;
                    } else if (r[at] == 'l') {
                        f.lowpass = -std::stoi(r.substr(at + 1), &n);
                        at += n;
                    }
                }
                f.next = std::stod(r.substr(r.find(':') + 1));
                floods.push_back(f);
            }
        } else if (k.rfind("flood.", 0) == 0) floods.at(num("flood.")).next = std::stod(v);
        else if (k == "floodscale")
            for (auto &f : floods) f.next *= std::stod(v); // the whole ladder higher or lower
        else if (k == "gates") {
            if (v == "0") {
                gate.layers.clear();
                phasesum.clear();
                step_half = 0;
            }
        } // gates=0: none
        else if (k.rfind("gate.", 0) == 0) {
            auto &l = gate.layers.at(num("gate."));
            const Channel c = l.channel;
            const int o = l.octave;
            const double ce = l.centre;
            auto layers = gate.layers;
            gate.layers.clear();
            for (size_t i = 0; i < layers.size(); i++)
                if (int(i) == num("gate.")) gate.add(c, o, ce, std::stod(v));
                else gate.layers.push_back(layers[i]);
        } else if (k.rfind("look.", 0) == 0) looks.at(num("look.")).value = std::stod(v);
        else if (k == "looks") {
            if (v == "0") looks.clear();
        } else if (k == "phasecost") phasecost_limit = std::stod(v);
        else if (k == "gatecost") gatecost_limit = std::stod(v);
        else if (k == "gatesteps") {
            char c;
            std::istringstream in(v);
            in >> step_half >> c >> step_limit[0] >> c >> step_limit[1];
        } // HALF:LIMIT1:LIMIT2
        else if (k.rfind("disc.", 0) == 0)
            discs.at(num("disc.")).limit = std::stod(v);
        else if (k.rfind("area.", 0) == 0) {
            const int i = num("area.");
            areas.at(i / 2).limit[i & 1] = std::stod(v);
        } else if (k.rfind("cut.", 0) == 0) cuts.at(num("cut.")).value = std::stod(v);
        else if (k.rfind("cutfirst.", 0) == 0) cuts.at(num("cutfirst.")).first = std::stod(v);
        else if (k == "amp") amp = std::stod(v);
        else if (k == "ampsub") amp_sub = std::stoi(v);
        else if (k == "ampmargin") amp_margin = std::stod(v);
        else if (k == "worth") {
            const auto c = v.find(':');
            worth_tilt = std::stod(v);
            worth_min = c == std::string::npos ? -1e30 : std::stod(v.substr(c + 1));
        } // worth=TILT:VALUE (worth=0: none)
        // joint=KEEP[,lead=h-8][,side=2][,bar=2]
        else if (k == "joint") {
            std::istringstream in(v);
            std::string o;
            std::getline(in, o, ',');
            joint_keep = std::stod(o);
            while (std::getline(in, o, ',')) joint_option(o);
        } else if (k == "take") take = std::clamp(std::stoi(v), 1, 256);
        else if (k == "hold") {
            const auto c = v.find(':');
            hold = std::stoi(v);
            if (c != std::string::npos) hold_wait = std::stod(v.substr(c + 1));
        } // hold=STEP[:SECONDS]
        else if (k == "joint2")
            joint2_keep = std::stod(v);
        else if (k == "jointcost") {
            std::string t = v;
            for (auto &ch : t)
                if (ch == ':') ch = ' ';
            std::istringstream in(t);
            in >> cost_keep;
            double a;
            int n;
            if (in >> a) {
                cost_bar1 = a;
                if (in >> a) {
                    cost_bar2 = a;
                    if (in >> a) {
                        cost_trait = a;
                        if (in >> n) cost_views = n;
                    }
                }
            }
        }
        // gatewide=F: every window and the phase sum F times as wide
        else if (k == "seqevery")
            seq_every = std::stoi(v);
        else if (k == "seqexact") seq_exact = std::stoi(v);
        else if (k == "seq") {
            const auto c = v.find(':');
            seq_keep = std::stod(v);
            seq_keep2 = c == std::string::npos ? 0 : std::stod(v.substr(c + 1));
        } else if (k == "gatewide") {
            for (auto &l : gate.layers) {
                l.half = std::min(.5, l.half * std::stod(v));
                l.h45 = uint64_t(l.half * double(PHASE_ONE));
            }
            if (phasesum_sq) phasesum_limit *= std::stod(v) * std::stod(v);
            else phasesum_limit += (std::stod(v) - 1) * phasesum_room();
        } else if (k == "gatehalf") {
            std::istringstream in(v);
            std::string a;
            while (std::getline(in, a, ',')) {
                const auto c = a.find(':');
                const char ch = a.at(0);
                const int o = std::stoi(a.substr(1));
                bool found = false; // gatehalf=h-8:0.1,c-9:0.2
                for (auto &l : gate.layers)
                    if (CHANNEL_NAMES[l.channel][0] == ch && l.octave == o) {
                        l.half = std::min(.5, std::stod(a.substr(c + 1)));
                        l.h45 = uint64_t(l.half * double(PHASE_ONE));
                        found = true;
                    }
                if (!found) throw std::runtime_error("gatehalf: no such window: " + a);
            }
        }
        // traits=F: all their weights F times (0: none)
        else if (k == "traits") {
            const double f = std::stod(v);
            if (f == 0) traits.clear();
            for (auto &t : traits) t.alpha *= f;
        }
        // tilt=T, tiltx=F: F times the profile's
        else if (k == "worthkeep")
            worth_keep = std::stod(v);
        else if (k == "tilt") worth_tilt = std::stod(v);
        else if (k == "tiltx") worth_tilt *= std::stod(v);
        else if (k == "worthterms") {
            if (v == "0") worth_terms.clear(), worth_either = -1;
        }

        // worthfirst=V:SUB[:TERMS] (worthfirst=0: none)
        else if (k == "worthsub")
            worth_sub = std::stoi(v);
        else if (k == "worthseq") worth_seq = std::stoi(v);
        else if (k == "peaks") set_peaks(v);
        else if (k == "worthfirst") set_first(v);
        else if (k == "exact") {
            exact_blur = std::stoi(v) != 0;
            mark_exact();
        } // exact=1|0
        else if (k == "fa")
            scan_fa = std::stod(v);
        else if (k == "bandslope") band_r = std::stod(v);
        else if (k == "places") places = std::stoi(v);
        else if (k == "pairmove") pair_move = std::stod(v);
        else if (k == "sites") sites = std::stoi(v);
        else if (k == "radius") radius = std::stoll(v);
        else return false;
        text += "# override " + kv + "\n";
        return true;
    }
    // the variance of what channel c's area octaves from step `from` on still bring (side >= 0: of step `from` only
    // that stack), world halves lo, hi
    double area_left(uint64_t lo, uint64_t hi, int c, int from, int side) const {
        double v = 0;
        const Channel ch = area_channels[c].channel;
        const OctavePlan plan(CONFIGS[world][ch]);
        for (int i = from; i < int(areas.size()); i++)
            if (areas[i].ch == c)
                for (int k = 0; k < 2; k++)
                    if (i > from || side < 0 || side == k) {
                        const double a = plan.weight[plan.index_of(areas[i].octave)] * plan.factor;
                        v += a * a *
                             area_var_of(area_grid.blur, plan.frequency[plan.index_of(areas[i].octave)])
                                 .at(double(Gate::phase(lo, hi, world, ch, areas[i].octave, k)) / double(PHASE_ONE));
                    }
        return v;
    }
    double phase_cost(uint64_t seed) const {
        uint64_t lo, hi;
        world_halves(seed, lo, hi);
        double sum = 0;
        for (const auto &l : phasecost)
            for (int side = 0; side < 2; side++) {
                double d =
                    std::fabs(double(Gate::phase(lo, hi, world, l.channel, l.octave, side)) / double(PHASE_ONE) - l.centre);
                d -= std::floor(d);
                d = 2 * std::min(d, 1 - d);
                sum += l.weight * d * d * (3 - 2 * d);
            }
        for (size_t c = 0; c < area_channels.size(); c++) sum += area_term(area_channels[c], 0, area_left(lo, hi, int(c), 0, -1));
        return sum;
    }
    // gatesteps, but for the line's own limit (the scalar test)
    bool steps_pass(uint64_t seed) const {
        if (step_half <= 0) return true;
        uint64_t lo, hi;
        world_halves(seed, lo, hi);
        double sum = 0;
        for (int i = 0; i < 2; i++) {
            const auto &l = phasecost[i];
            for (int side = 0; side < 2; side++) {
                double d =
                    std::fabs(double(Gate::phase(lo, hi, world, l.channel, l.octave, side)) / double(PHASE_ONE) - l.centre);
                d -= std::floor(d);
                d = std::min(d, 1 - d);
                if (!i && !side && d > step_half) return false;
                d *= 2;
                sum += l.weight * d * d * (3 - 2 * d);
            }
            if (sum > step_limit[i]) return false;
        }
        return true;
    }
    std::vector<SumLayer> gatecost_sums() const {
        std::vector<SumLayer> v;
        for (const auto &l : gatecost) v.push_back({l.channel, l.octave, l.centre == .5 ? l.weight : -l.weight});
        return v;
    }
    // the phasecost line of a (0, 0) profile as sums that the gate can take beside its windows: empty where it cannot
    // (another centre, more terms than it has room for, an area whose own part may be under 0)
    std::vector<SumLayer> phasecost_in_gate() const {
        std::vector<SumLayer> v;
        if (region != "origin" || !areas.empty() || phasecost.size() > 12) return v;
        for (const auto &l : phasecost) {
            if ((l.centre != 0 && l.centre != .5) || l.weight <= 0) return {};
            v.push_back({l.channel, l.octave, l.centre == .5 ? l.weight : -l.weight});
        }
        return v;
    }
    bool gatecost_pass(uint64_t seed) const { // (the scalar test)
        if (gatecost.empty()) return true;
        uint64_t lo, hi;
        world_halves(seed, lo, hi);
        double sum = 0;
        for (const auto &l : gatecost)
            for (int side = 0; side < 2; side++) {
                double d =
                    std::fabs(double(Gate::phase(lo, hi, world, l.channel, l.octave, side)) / double(PHASE_ONE) - l.centre);
                d = 2 * std::min(d, 1 - d);
                sum += l.weight * d * d * (3 - 2 * d);
            }
        return sum <= gatecost_limit;
    }
    // a whole-world profile's phasecost line, as the gate's sum on the card takes it: WEIGHT > 0: wanted near mid-cell,
    // < 0: near 0
    std::vector<SumLayer> phasecost_sums() const {
        std::vector<SumLayer> v;
        if (region != "origin")
            for (const auto &l : phasecost) v.push_back({l.channel, l.octave, l.centre == .5 ? l.weight : -l.weight});
        return v;
    }
    // the phase-sum gate on a seed that passed the windows (scalar)
    bool phasesum_pass(uint64_t seed) const {
        if (region != "origin" && !phasecost.empty() && phase_cost(seed) > phasecost_limit) return false;
        if (phasesum.empty()) return true;
        uint64_t lo, hi;
        world_halves(seed, lo, hi);
        double sum = 0;
        for (const auto &l : phasesum)
            for (int side = 0; side < 2; side++) {
                const double v = double(Gate::phase(lo, hi, world, l.channel, l.octave, side)) / double(PHASE_ONE);
                sum += l.weight * (phasesum_sq ? (v - 0.5) * (v - 0.5) : std::fabs(v - 0.5));
            }
        return sum <= phasesum_limit;
    }
    void mark_exact() {
        for (auto &t : coarse) t.exact = exact_blur && t.blur > 0;
    }
    static Profile load(const std::string &path) {
        Profile p;
        p.path = path;
        std::ifstream f(path);
        if (!f) throw std::runtime_error("cannot read " + path);
        std::stringstream ss;
        ss << f.rdbuf();
        p.text = ss.str();
        std::istringstream lines(p.text);
        std::string l;
        while (std::getline(lines, l)) p.line(l);
        p.mark_exact();
        if (!p.gatecost.empty() && !p.phasesum.empty()) throw std::runtime_error(path + ": gatecost or phasesum, not both");
        if (!p.looks.empty())
            for (const auto &d : p.discs)
                if (d.var > 0)
                    throw std::runtime_error(path +
                                             ": 'disc .. var=' and 'look' use the same room on the card: one or the other");
        if (!p.areas.empty() && (p.area_grid.step <= 0 || !p.discs.empty() || !p.looks.empty()))
            throw std::runtime_error(path + ": area lines need an areagrid line and go without disc and look lines");
        if (p.area_grid.blur > 0) {
            for (auto &c : p.area_channels) c.base = c.centre * c.centre / (2 * c.width * c.width);
            const size_t n = p.area_grid.points().size();
            if (n != 1 && n != 9 && n != 25)
                throw std::runtime_error(
                    path +
                    ": areablur wants an areagrid of one point (REACH 0), 3 x 3 or 5 x 5 points (REACH 1.42 or 2.83 times STEP)");
        }
        if (p.areas.empty() && (p.area_grid.step > 0 || !p.area_channels.empty()))
            throw std::runtime_error(path + ": areagrid and areachannel lines without area lines");
        if (p.biome < 0) throw std::runtime_error(path + ": no target");
        p.key = std::string(p.world == LB ? "lb" : "sb") + "/" + p.region + "/" + biome_key(p.biome);
        return p;
    }
};
}
