// core/gpu/seqscreen.hpp: the whole-world engine's screen by gradient sequences (a profile's `seq KEEP [KEEP2]`), set
// up from the profile. The steps are the octaves of the scan's terms (at the worth's tilt) and of the profile's `trait`
// lines, each in both stacks. What they are worth is measured first: on a million made-up worlds (the y phases drawn
// from the gate's windows), which gives the order (the largest spread first) and the levels: the sum of all steps that
// KEEP of the gated worlds reach, and after each step what all but 2% of those have by then.
// With KEEP2 the worlds that pass have their widest steps' numbers replaced, one after the other, by the exact worth of
// that octave alone (ln mean exp over its blurred table), and KEEP2 of them go on; the levels come from the first
// worlds that pass, counted from index 0.
#pragma once
#include "cudaseq.h"
#include "worldworth.hpp"
#include "../gpugate.hpp"
#include "../profile.hpp"
#include "../seqstat.hpp"
#include "../tables.hpp"
#include <atomic>
#include <chrono>
#include <memory>
#include <thread>

namespace octavian {
struct SeqScreen {
    // worth: k, sigma of the scan's terms there; traits: alpha x weight^2, sigma
    struct Octave {
        Channel channel;
        int octave, side;
        std::vector<std::pair<double, double>> worth, traits;
        double spread = 0;
    };
    std::unique_ptr<CudaSeq> seq, extra;
    std::vector<CudaSeqStep> steps;
    std::vector<Octave> oct;
    std::vector<float> level; // (sorted: the widest first)
    // look: an exact octave's first look takes every second or fourth row and column (1: there is none), and its level look2
    std::vector<int> exact;
    std::vector<float> level2;
    std::string text;
    std::vector<int> look;
    int every = 1;
    std::vector<float> look2;
    double cost_trait = 0;
    bool cost_on = false;
    uint64_t gcells[3] = {}, gworlds = 0;
    bool joint_on = false, joint_two = false;
    float joint_level = 0, joint_first = -1e30f, joint_fit[4] = {};
    std::string joint_text;
    // `seq .. quick`: the exact octaves on every step[0]-th cell first (level1; way1: after each octave but the last),
    // then on every step[1]-th (level2)
    std::vector<int> step[2];
    std::vector<float> way1;
    float level1 = 0;
    double way = 0;
    static constexpr uint32_t CAP = 1u << 21;
    std::string name(int s) const {
        return std::string(1, CHANNEL_NAMES[oct[s].channel][0]) + std::to_string(oct[s].octave) + (oct[s].side ? "B" : "A");
    }
    static int scheme_of(const Profile &P) { return P.scheme == Scheme::AP ? 0 : P.scheme == Scheme::SPLITMIX ? 1 : 2; }
    // the step of an octave: the worth part, the traits' part or both (forms of the same correlations, so one
    // permutation gives the sum)
    static CudaSeqStep step_of(const Profile &P, const Octave &o, bool worth, bool traits) {
        const NoiseConfig &cf = CONFIGS[P.world][o.channel];
        const uint64_t *salt = octave_salt(o.octave);
        CudaSeqStep c{cf.a, cf.b, salt[0], salt[1], o.side, 0, 1, {}};
        auto add = [&](const SeqShape &S, double weight) {
            if (c.forms == 4) throw std::runtime_error("more than 4 blurs of one octave in the coarse and trait lines");
            CudaSeqForm &F = c.f[c.forms++];
            F.k2 = float(weight / 512);
            F.lags = S.lags;
            c.lags = std::max(c.lags, S.lags);
            for (int d = 0; d < 16; d++) {
                F.i00[d] = S.i00[d];
                F.i11[d] = S.i11[d];
                F.i01[d] = S.i01[d];
            }
        };
        if (worth)
            for (size_t i = 0; i < o.worth.size(); i++)
                for (size_t j = i; j < o.worth.size(); j++)
                    add(seq_shape(o.worth[i].second, o.worth[j].second), (i == j ? 1 : 2) * o.worth[i].first * o.worth[j].first);
        if (traits)
            for (auto &t : o.traits) add(seq_shape(t.second), t.first);
        return c;
    }

    // `joint2`: a second joint worth with terms and traits of its own for the worlds that pass the first; its value is
    // what the engine logs
    std::unique_ptr<SeqScreen> second;
    float second_level = -1e30f;
    bool init_second(const Profile &P) {
        Profile Q = P;
        Q.worth_terms = P.joint2_terms;
        Q.worth_either = -1;
        Q.worth_tilt = 1;
        Q.traits = P.joint2_traits;
        Q.seqtraits.clear();
        Q.joint_lead.clear();
        Q.joint_side = 0;
        Q.joint_bar = 0;
        auto s = std::make_unique<SeqScreen>();
        std::vector<Octave> v;
        if (!joint_terms(Q, 0, v)) return false;
        const int scheme = scheme_of(P);
        s->seq = std::make_unique<CudaSeq>();
        if (!s->seq->init({step_of(Q, v[0], true, false)}, scheme, 64)) return false;
        std::vector<CudaSeqStep> only;
        for (const auto &t : Q.traits)
            for (int side = 0; side < 2; side++) {
                const OctavePlan plan(CONFIGS[P.world][t.channel]);
                const int j = plan.index_of(t.octave);
                if (j < 0) continue;
                const double k = plan.factor * plan.weight[j];
                only.push_back(step_of(
                    P, Octave{t.channel, t.octave, side, {}, {{t.alpha * k * k, std::min(4.5, t.blur * plan.frequency[j])}}, 0},
                    false, true));
            }
        if (!only.empty()) {
            s->extra = std::make_unique<CudaSeq>();
            if (!s->extra->init(only, scheme, 64)) return false;
        }
        if (!s->init_joint(Q)) return false;
        second = std::move(s);
        return true;
    }

    bool init(const Profile &P) {
        // (the gate layer and stack an octave's y fraction comes from)
        steps.clear();
        oct.clear();
        level.clear();
        std::vector<std::pair<int, int>> layer;
        auto at = [&](Channel c, int octave, int side) -> Octave & {
            for (auto &o : oct)
                if (o.channel == c && o.octave == octave && o.side == side) return o;
            oct.push_back({c, octave, side, {}, {}, 0});
            return oct.back();
        };
        for (int side = 0; side < 2; side++) {
            if (P.seqtraits.empty())
                for (const auto &t : P.worth_scores()) {
                    const OctavePlan plan(CONFIGS[P.world][t.channel]);
                    const int j = plan.index_of(t.octave);
                    if (j < 0 || P.worth_tilt == 0) continue;
                    at(t.channel, t.octave, side)
                        .worth.push_back(
                            {P.worth_tilt * t.coef * plan.factor * plan.weight[j], std::min(4.5, t.blur * plan.frequency[j])});
                }
            for (const auto &t : P.seqtraits.empty() ? P.traits : P.seqtraits) {
                const OctavePlan plan(CONFIGS[P.world][t.channel]);
                const int j = plan.index_of(t.octave);
                if (j < 0) continue;
                const double k = plan.factor * plan.weight[j];
                at(t.channel, t.octave, side).traits.push_back({t.alpha * k * k, std::min(4.5, t.blur * plan.frequency[j])});
            }
        }
        for (const auto &o : oct) {
            steps.push_back(step_of(P, o, true, true));
            int g = -1;
            for (size_t q = 0; q < P.gate.layers.size(); q++)
                if (P.gate.layers[q].channel == o.channel && P.gate.layers[q].octave == o.octave) g = int(q);
            layer.push_back({g, o.side});
        }
        // (what the `trait` lines add to the table worth; with `seqtrait` lines the steps hold something else)
        const int scheme = scheme_of(P);
        std::vector<CudaSeqStep> only;
        if (P.seqtraits.empty()) {
            for (const auto &o : oct)
                if (!o.traits.empty()) only.push_back(step_of(P, o, false, true));
        } else
            for (const auto &t : P.traits)
                for (int side = 0; side < 2; side++) {
                    const OctavePlan plan(CONFIGS[P.world][t.channel]);
                    const int j = plan.index_of(t.octave);
                    if (j < 0) continue;
                    const double k = plan.factor * plan.weight[j];
                    only.push_back(step_of(
                        P,
                        Octave{t.channel, t.octave, side, {}, {{t.alpha * k * k, std::min(4.5, t.blur * plan.frequency[j])}}, 0},
                        false, true));
                }
        extra.reset();
        if (!only.empty()) {
            extra = std::make_unique<CudaSeq>();
            if (!extra->init(only, scheme, 64)) return false;
        }
        const uint32_t n = 1u << 20;
        const size_t m = steps.size();
        seq = std::make_unique<CudaSeq>();
        if (!m || !seq->init(steps, scheme, CAP)) return false;
        std::vector<float> fy(m * n), v;
        // y phases as the gate lets them through, by rejection: a strict phasesum takes a few in ten thousand of its
        // windows, so all cores draw, and a draw stops as soon as the sum cannot come down to the limit any more
        {
            const size_t L = P.gate.layers.size();
            std::vector<double> weight(L, 0.);
            double low = 0;
            for (const auto &l : P.phasesum)
                for (size_t q = 0; q < L; q++)
                    if (P.gate.layers[q].channel == l.channel && P.gate.layers[q].octave == l.octave) {
                        weight[q] += l.weight;
                        break;
                    }
            std::vector<size_t> order(L);
            for (size_t q = 0; q < L; q++) {
                order[q] = q;
                low += std::min(0., weight[q]);
            }
            std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) {
                return std::fabs(weight[x]) * std::min(.5, P.gate.layers[x].half) >
                       std::fabs(weight[y]) * std::min(.5, P.gate.layers[y].half);
            });
            constexpr uint32_t PARTS = 64;
            std::atomic<uint32_t> next{0};
            std::vector<std::thread> pool;
            auto work = [&] {
                std::vector<std::array<double, 2>> ph(L);
                for (uint32_t c; (c = next++) < PARTS;) {
                    Random r(12345 + c);
                    for (uint32_t i = uint32_t(uint64_t(n) * c / PARTS); i < uint32_t(uint64_t(n) * (c + 1) / PARTS); i++) {
                        for (;;) {
                            double sum = low;
                            bool in = true;
                            for (const size_t q : order) {
                                const auto &l = P.gate.layers[q];
                                for (int s = 0; s < 2; s++) {
                                    const double u = l.centre + std::min(.5, l.half) * (2 * r.uniform() - 1);
                                    ph[q][s] = u - std::floor(u);
                                }
                                {
                                    const double d0 = std::fabs(ph[q][0] - .5), d1 = std::fabs(ph[q][1] - .5);
                                    sum += P.phasesum_sq ? weight[q] * (d0 * d0 + d1 * d1)
                                                         : weight[q] * (d0 + d1) - std::min(0., weight[q]);
                                }
                                if (!P.phasesum.empty() && sum > P.phasesum_limit) {
                                    in = false;
                                    break;
                                }
                            }
                            if (in) break;
                        }
                        for (size_t s = 0; s < m; s++)
                            fy[s * n + i] = float(layer[s].first >= 0 ? ph[layer[s].first][layer[s].second] : r.uniform());
                    }
                }
            };
            for (unsigned k = std::min(8u, std::max(1u, std::thread::hardware_concurrency())); k-- > 1;) pool.emplace_back(work);
            work();
            for (auto &x : pool) x.join();
        }
        if (!seq->sample(1, n, fy, v)) return false;
        for (size_t s = m; s-- > 1;)
            for (uint32_t i = 0; i < n; i++) v[s * n + i] -= v[(s - 1) * n + i]; // (each step's own value)
        std::vector<std::pair<double, int>> o;
        for (size_t s = 0; s < m; s++) {
            double a = 0, b = 0;
            for (uint32_t i = 0; i < n; i++) {
                const double x = v[s * n + i];
                a += x;
                b += x * x;
            }
            o.push_back({-std::sqrt(std::max(0., b / n - a / n * (a / n))), int(s)});
        }
        std::sort(o.begin(), o.end());
        std::vector<float> part(m * n);
        std::vector<CudaSeqStep> st;
        std::vector<Octave> te;
        for (size_t s = 0; s < m; s++) {
            st.push_back(steps[o[s].second]);
            te.push_back(oct[o[s].second]);
            te.back().spread = -o[s].first;
            for (uint32_t i = 0; i < n; i++) part[s * n + i] = (s ? part[(s - 1) * n + i] : 0.f) + v[size_t(o[s].second) * n + i];
        }
        steps = st;
        oct = te;
        std::vector<float> t(part.end() - n, part.end());
        std::sort(t.begin(), t.end(), std::greater<float>());
        // (past the sample: an exponential tail)
        double last;
        const double want = P.seq_keep * n;
        if (want >= 100) last = t[std::min<size_t>(size_t(want), n - 1)];
        else last = t[100] + (t[100] - t[1000]) * std::log(100 / want) / std::log(10.);
        // (the way to the levels, from the best 2000 or more)
        const float pick = std::min(float(last), t[2000]);
        level.assign(m, float(last));
        for (size_t s = 0; s + 1 < m; s++) {
            std::vector<float> rest;
            for (uint32_t i = 0; i < n; i++)
                if (part[(m - 1) * n + i] >= pick) rest.push_back(part[(m - 1) * n + i] - part[s * n + i]);
            std::sort(rest.begin(), rest.end());
            level[s] = float(last) - rest[size_t(.98 * double(rest.size() - 1))];
        }
        seq = std::make_unique<CudaSeq>();
        if (!seq->init(steps, scheme, CAP)) return false;
        seq->levels(level);
        char b[160];
        snprintf(b, sizeof b, "sequences, %.3g of the gated worlds:", P.seq_keep);
        text = b;
        for (size_t s = 0; s < m; s++) {
            size_t in = 0;
            for (uint32_t i = 0; i < n; i++) {
                bool ok = true;
                for (size_t q = 0; q < s && ok; q++) ok = part[q * n + i] >= level[q];
                in += ok;
            }
            snprintf(b, sizeof b, " %s >= %.2f (sd %.2f, %.3g get there)", name(int(s)).c_str(), level[s], oct[s].spread,
                     double(in) / n);
            text += b;
        }
        return true;
    }
    // the octaves whose worth is made exact: those of a spread of 0.15 and more whose blur is 0.5 to 2.4 lattice cells, at most 4
    bool init_exact(const Profile &P, double least = .15, size_t most = 4) {
        std::vector<CudaSeqWorth> W;
        exact.clear();
        step[0].clear();
        step[1].clear();
        way = P.seq_way;
        every = P.seq_every;
        for (size_t s = 0; s < oct.size() && exact.size() < most; s++) {
            // (under half a cell one point a cell is too few; a sum of two blurs is no product of 1-D shapes: such an
            // octave keeps its second-order number)
            if (oct[s].worth.size() != 1 || oct[s].spread < least) continue;
            const double sig = oct[s].worth[0].second;
            if (sig < .5 || sig > 2.4) {
                fprintf(stderr,
                        "seq: an octave of spread %.2f stays inexact, its blur is %.2f of its lattice cells (.5 to 2.4)\n",
                        oct[s].spread, sig);
                continue;
            }
            const int r = int(std::ceil(.5 + 2.2 * sig)), taps = r <= 2 ? 4 : r == 3 ? 6 : r == 4 ? 8 : 12;
            const BlurShape &B = blur_shape(sig);
            W.push_back({step_of(P, oct[s], true, false), float(oct[s].worth[0].first), taps, B.r, BlurShape::PER, B.p0.data(),
                         B.p1.data(), int(B.p0.size())});
            exact.push_back(int(s));
            if (P.seq_quick) {
                auto fits = [&](double cells) {
                    const int q = cells >= 4 ? 4 : cells >= 2 ? 2 : 1;
                    return q == 4 && taps == 6 ? 2 : q;
                };
                step[0].push_back(fits(1.75 * sig));
                step[1].push_back(fits(.88 * sig));
            }
        }
        return seq->worth_init(W);
    }
    // the terms of the worth as octaves of one stack; the joint worth takes one blur an octave
    // (side 2, 3: the stacks with the channel turned round that may have either sign)
    static bool joint_terms(const Profile &P, int side, std::vector<Octave> &v) {
        for (const auto &t : P.worth_scores(side > 1)) {
            const OctavePlan plan(CONFIGS[P.world][t.channel]);
            const int j = plan.index_of(t.octave);
            if (j < 0) continue;
            const double sig = t.blur * plan.frequency[j], k = P.worth_tilt * t.coef * plan.factor * plan.weight[j];
            bool had = false;
            for (auto &o : v)
                if (o.channel == t.channel && o.octave == t.octave) {
                    if (std::fabs(o.worth[0].second - sig) > 1e-6) return false;
                    o.worth[0].first += k;
                    had = true;
                }
            if (!had) {
                v.push_back({t.channel, t.octave, side & 1, {{k, sig}}, {}, 0});
                v.back().spread = std::fabs(k) * std::sqrt(blur_variance(blur_shape(sig), 0));
            }
        }
        return !v.empty();
    }
    // the joint worth: the lead is the octave of the largest spread (or the profile's), with 1, 2 or 4 points a cell
    // and axis as its blur asks for
    bool init_joint(const Profile &P) {
        std::vector<CudaJoint> S[4];
        joint_two = P.worth_either >= 0;
        const int stacks = joint_two ? 4 : 2;
        joint_text = joint_two ? "joint worth, either sign," : "joint worth";
        int side = P.joint_side;
        char b[160];
        double part = 1;
        bool narrow = false;
        for (int s = 0; s < stacks; s++) {
            std::vector<Octave> v;
            if (!joint_terms(P, s, v)) return false;
            std::sort(v.begin(), v.end(), [](const Octave &a, const Octave &b) { return a.spread > b.spread; });
            double all = 0;
            for (auto &o : v) all += o.spread * o.spread;
            auto take_of = [](double sig) {
                return 1 <= 1.3 * sig ? 1 : .5 <= 1.3 * sig ? 2 : .5 <= 1.7 * sig ? 4 : 0;
            }; // (a point every 1.3 blurs or closer)
            int lead = -1;
            if (!P.joint_lead.empty()) {
                for (size_t i = 0; i < v.size(); i++)
                    if (std::string(1, CHANNEL_NAMES[v[i].channel][0]) + std::to_string(v[i].octave) == P.joint_lead)
                        lead = int(i);
            }
            // (the strongest, or one nearly as strong that wants fewer points)
            else
                for (size_t i = 0; i < v.size(); i++) {
                    const int take = take_of(v[i].worth[0].second);
                    if (take && (lead < 0 || (take < take_of(v[lead].worth[0].second) &&
                                              v[i].spread * v[i].spread >= .6 * v[lead].spread * v[lead].spread)))
                        lead = int(i);
                }
            if (lead >= 0) side = P.joint_side ? P.joint_side : std::max(s ? side : 1, take_of(v[lead].worth[0].second));
            if (lead < 0) return false;
            std::rotate(v.begin(), v.begin() + lead, v.begin() + lead + 1);
            const int o0 = v[0].octave;
            part = std::min(part, v[0].spread * v[0].spread / all);
            narrow = o0 >= -7;
            std::stable_partition(v.begin() + 1, v.end(), [&](const Octave &o) { return o.octave >= o0; });
            // (what adds under .2% of the variance is left out, under 2% if it would take too many taps)
            for (const auto &o : v) {
                const int rel = o.octave - o0;
                if (rel < -2) return false;
                const double sig = o.worth[0].second;
                const int r = std::max(2, int(std::ceil(.5 + 2.2 * sig))), taps = S[s].empty() && r == 5 ? 12 : 2 * r;
                if (o.spread * o.spread < (taps > 20 ? .02 : joint_least) * all && S[s].size()) continue;
                if (taps > 20) return false;
                const BlurShape &B = blur_shape(sig);
                S[s].push_back({{step_of(P, o, true, false), float(o.worth[0].first), taps, B.r, BlurShape::PER, B.p0.data(),
                                 B.p1.data(), int(B.p0.size())},
                                rel});
                if (!s) {
                    snprintf(b, sizeof b, " %c%d %.2f", CHANNEL_NAMES[o.channel][0], o.octave, o.spread);
                    joint_text += b;
                }
            }
        }
        // the bar by the lead's part of the variance: where it leads alone the sum lies far up in it, where others are
        // as strong, lower (measured among chosen worlds, tools/bench/seqbench)
        const double bar = P.joint_bar > 0 ? P.joint_bar
                           : side == 1     ? (part >= .55             ? 2.5
                                              : part >= .45 || narrow ? 2.1
                                                                      : 1.8)
                           : side == 2     ? (part >= .7 ? 2.5 : 2.3)
                           : part >= .7    ? 2.5
                                           : 2.4;
        snprintf(b, sizeof b, " (%d a cell%s, bar %.2f sd)", side * side, P.joint_every == 2 ? " of 2 x 2" : "", bar);
        joint_text += b;
        if (!seq->joint_init(S, side, float(bar), stacks, P.joint_every)) return false;
        joint_on = true;
        return true;
    }
    // two signs of the either-sign channel: the worths of both added up
    static float both(float x, float y) {
        const float m = std::max(x, y);
        return m + std::log1p(std::exp(std::min(x, y) - m));
    }
    bool joint(const std::vector<uint64_t> &idx, std::vector<float> &val, std::vector<float> *listed = nullptr) {
        std::vector<float> h, a, b, l;
        if (!seq->joint(0, idx, val, h, listed) || !seq->joint(1, idx, b, h, listed ? &l : nullptr)) return false;
        for (size_t i = 0; i < val.size(); i++) {
            val[i] += b[i];
            if (listed) (*listed)[i] = std::max((*listed)[i], l[i]);
        }
        if (joint_two) {
            if (!seq->joint(2, idx, a, h) || !seq->joint(3, idx, b, h)) return false;
            for (size_t i = 0; i < val.size(); i++) val[i] = both(val[i], a[i] + b[i]);
        }
        return add_traits(idx, val);
    }
    // the level KEEP of these worlds reach, and one after the first stack alone: what stack A's number, its half
    // variances and the sequences' sum say of the whole (least squares), so low that 98.5% of the worlds that reach the
    // last level pass
    bool set_joint(const std::vector<uint64_t> &idx, const std::vector<float> &sum, double keep) {
        const size_t n = idx.size();
        const int signs = joint_two ? 2 : 1;
        std::vector<float> A[2], h, b, hb, w1[2], w(n);
        if (!n) return false;
        for (int g = 0; g < signs; g++) {
            if (!seq->joint(2 * g, idx, A[g], h) || !seq->joint(2 * g + 1, idx, b, hb)) return false;
            w1[g].resize(n);
            for (size_t i = 0; i < n; i++) w1[g][i] = A[g][i] + b[i];
            if (!add_traits(idx, w1[g])) return false;
        }
        for (size_t i = 0; i < n; i++) w[i] = signs > 1 ? both(w1[0][i], w1[1][i]) : w1[0][i];
        std::vector<float> t = w;
        std::sort(t.begin(), t.end(), std::greater<float>());
        joint_level = t[std::min(n - 1, size_t(keep * double(n)))];
        // (either sign: the fit is of one sign's worth by that sign's number, and a world goes on by its better sign)
        double M[4][5] = {};
        for (int g = 0; g < signs; g++)
            for (size_t i = 0; i < n; i++) {
                const double x[5] = {1, A[g][i], h[i], sum[i], w1[g][i]};
                for (int r = 0; r < 4; r++)
                    for (int c = 0; c < 5; c++) M[r][c] += x[r] * x[c];
            }
        for (int r = 0; r < 4; r++) M[r][r] += 1e-3 * double(n) * (r > 0);
        for (int r = 0; r < 4; r++)
            for (int q = 0; q < 4; q++)
                if (q != r) {
                    const double f = M[q][r] / M[r][r];
                    for (int c = r; c < 5; c++) M[q][c] -= f * M[r][c];
                }
        for (int r = 0; r < 4; r++) joint_fit[r] = float(M[r][4] / M[r][r]);
        std::vector<float> p, all(n);
        for (size_t i = 0; i < n; i++) {
            all[i] = first_joint(A[0][i], h[i], sum[i]);
            if (signs > 1) all[i] = std::max(all[i], first_joint(A[1][i], h[i], sum[i]));
            if (w[i] >= joint_level) p.push_back(all[i]);
        }
        std::sort(p.begin(), p.end());
        joint_first = p[size_t(.015 * double(p.size()))];
        size_t go = 0;
        for (float x : all) go += x >= joint_first;
        char c[160];
        snprintf(c, sizeof c, " >= %.3f (%.3g of %zu; %.2f pass after the first stack)", joint_level, keep, n,
                 double(go) / double(n));
        text += "; " + joint_text + c;
        return true;
    }
    float first_joint(float a, float h, float sum) const {
        return joint_fit[0] + joint_fit[1] * a + joint_fit[2] * h + joint_fit[3] * sum;
    }
    // the same number without the traits on the CPU, whole tables of STEP quarts a point
    static double joint_on_cpu(const Profile &P, uint64_t seed, int step) {
        Sampler c;
        c.reset(seed, P.world);
        double all = 0;
        for (int s = 0; s < 2; s++) {
            std::vector<Octave> v;
            if (!joint_terms(P, s, v)) return 0;
            double wide = 0;
            for (const auto &o : v) {
                const OctavePlan plan(CONFIGS[P.world][o.channel]);
                wide = std::max(wide, 256 / plan.frequency[plan.index_of(o.octave)]);
            }
            const int n = int(wide / step);
            std::vector<float> sum(size_t(n) * n, 0.f);
            for (const auto &o : v) {
                const OctavePlan plan(CONFIGS[P.world][o.channel]);
                const int j = plan.index_of(o.octave);
                add_blurred_octave(c.get(o.channel).octave[s][j], o.worth[0].first, step * plan.frequency[j], o.worth[0].second,
                                   n, sum);
            }
            double a = 0;
            for (float x : sum) a += std::exp(double(x));
            all += std::log(a / double(sum.size()));
        }
        return all;
    }
    // the joint cost score of the profile's first `cost_views` plain views (CudaSeq::cost): the first view's first
    // octave sets the grid; a view's octave of twice its cell goes last
    std::vector<const Profile::View *> cost_list(const Profile &P) const {
        std::vector<const Profile::View *> v;
        for (const auto &w : P.views)
            if (!w.slope && int(v.size()) < P.cost_views) v.push_back(&w);
        return v;
    }
    // (a view that seeks low values is turned over, so that the first one's bar is always from below; the lean scan's
    // lead views want coefficients over 0)
    static double cost_sign(const Profile::View &v) { return !v.abs && v.centre < 0 ? -1. : 1.; }
    bool init_cost(const Profile &P) {
        std::vector<CudaCostOct> o;
        std::vector<CudaCostView> v;
        int lead = 0;
        for (const auto *w : cost_list(P)) {
            const int at = int(v.size());
            const double sg = cost_sign(*w);
            v.push_back({float(sg * w->centre), float(w->width), w->abs});
            if (!at) lead = w->terms.at(0).octave;
            std::vector<CudaCostOct> mine;
            for (const auto &t : w->terms) {
                const OctavePlan plan(CONFIGS[P.world][t.channel]);
                const int j = plan.index_of(t.octave);
                if (j < 0 || t.slope) return false;
                const double k = sg * t.coef * plan.factor * plan.weight[j], sig = std::min(4.5, t.blur * plan.frequency[j]);
                for (const auto &m : mine)
                    if (m.w.k == float(k) && m.shift == t.octave - lead) return false;
                const int r = std::max(2, int(std::ceil(.5 + 2.2 * sig))), taps = r == 2 ? 4 : r == 3 ? 6 : r == 4 ? 8 : 12;
                if (r > 6) return false;
                const BlurShape &B = blur_shape(sig);
                const Octave one{t.channel, t.octave, 0, {{k, sig}}, {}, 0};
                mine.push_back({{step_of(P, one, true, false), float(k), taps, B.r, BlurShape::PER, B.p0.data(), B.p1.data(),
                                 int(B.p0.size())},
                                t.octave - lead,
                                at});
            }
            std::stable_sort(mine.begin(), mine.end(),
                             [](const CudaCostOct &a, const CudaCostOct &b) { return (a.shift < 0) < (b.shift < 0); });
            if (at == 0)
                std::stable_sort(mine.begin(), mine.end(),
                                 [](const CudaCostOct &a, const CudaCostOct &b) { return (a.shift == 0) > (b.shift == 0); });
            o.insert(o.end(), mine.begin(), mine.end());
        }
        return seq->cost_init(o, v, float(P.cost_bar1), float(P.cost_bar2));
    }
    // the same number on the CPU, with the same lists
    double cost_on_cpu(const Profile &P, uint64_t seed) const {
        Sampler s;
        s.reset(seed, P.world);
        const auto V = cost_list(P);
        const int lead = V[0]->terms[0].octave, n = 256;
        const double G = std::ldexp(1., -lead);
        std::vector<std::vector<float>> T[2];
        double var[2][8] = {}, all = 0;
        // (the last table: the first octave alone)
        for (int side = 0; side < 2; side++)
            for (size_t v = 0; v <= V.size(); v++) {
                const auto &w = *V[v % V.size()];
                std::vector<float> t(4 * n * n, 0.f);
                for (const auto &x : w.terms) {
                    if (v == V.size() && x.octave != lead) continue;
                    s.build(x.channel);
                    const OctavePlan plan(CONFIGS[P.world][x.channel]);
                    const int j = plan.index_of(x.octave);
                    const double f = plan.frequency[j], k = cost_sign(w) * x.coef * plan.factor * plan.weight[j];
                    const Perlin &o = s.noise[x.channel].octave[side][j];
                    add_blurred_octave(o, k, G * f, x.blur * f, 2 * n, t);
                    if (v < V.size()) var[side][v] += 2 * seq_half_variance(o, k, seq_shape(std::min(4.5, x.blur * f)));
                }
                T[side].push_back(t);
            }
        for (size_t v = 0; v < V.size(); v++) {
            const double w2 = V[v]->width * V[v]->width, c = V[v]->centre, a = w2 + var[0][v] + var[1][v];
            all += .5 * (c * c / a - std::log(w2 / a));
        }
        for (int side = 0; side < 2; side++) {
            double sum = 0;
            std::vector<double> h;
            for (size_t v = 0; v < V.size(); v++) {
                const double w2 = V[v]->width * V[v]->width, o = w2 + var[1 - side][v];
                h.push_back(.5 / o);
                all += .5 * std::log(w2 / o);
            }
            for (int z = 0; z < 2 * n; z++)
                for (int x = 0; x < 2 * n; x++) {
                    const size_t i = size_t(z) * 2 * n + x;
                    if (T[side][V.size()][i] < P.cost_bar1) continue;
                    double c = 0;
                    for (size_t v = 0; v < V.size(); v++) {
                        double y = T[side][v][i];
                        if (V[v]->abs) y = std::fabs(y);
                        y -= cost_sign(*V[v]) * V[v]->centre;
                        c += h[v] * y * y;
                        if (v == 1 && c > P.cost_bar2) {
                            c = 1e9;
                            break;
                        }
                    }
                    sum += std::exp(-c);
                }
            all += std::log(sum / (4. * n * n) + 1e-13);
        }
        return all;
    }
    // the traits' part added to the worlds' worth
    bool add_traits(const std::vector<uint64_t> &idx, std::vector<float> &val) {
        if (!extra || idx.empty()) return true;
        std::vector<float> d;
        if (!extra->total(idx, d)) return false;
        for (size_t i = 0; i < idx.size(); i++) val[i] += d[i];
        return true;
    }
    // the sequences' levels again, from worlds that really pass the gate: the made-up million is too few for a share
    // under 1e-4, and it draws the y phases one by one, while some octaves' phases are tied to each other (-5 to -6, -8
    // to -6 and -10 of one noise), so a gated octave holds the other one too. The levels are lowered until more than
    // the share pass, then set by the worlds that pass
    bool relevel(const Profile &P, GpuGate &gg, uint64_t block, double secs) {
        const double keep = P.seq_keep;
        const size_t m = level.size();
        if (!m || keep <= 0) return true;
        const std::vector<float> made = level;
        double sd = 0;
        for (const auto &o : oct) sd += o.spread * o.spread;
        sd = std::sqrt(sd);
        std::vector<uint64_t> i0;
        std::vector<float> s0;
        double drop = .5 * sd;
        char b[160];
        for (int go = 0; go < 10; go++, drop += (go < 3 ? .5 : 1.5) * sd) {
            for (size_t s = 0; s < m; s++) level[s] = made[s] - float(drop);
            seq->levels(level);
            i0.clear();
            s0.clear();
            uint64_t gated = 0, at = 0;
            const auto t0 = std::chrono::steady_clock::now();
            bool few = false;
            for (;;) {
                if (!feed(gg, at, block, i0, s0, gated)) return false;
                at += block;
                const double want = keep * double(gated),
                             t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                few = double(i0.size()) < 1.3 * want;
                if ((few && want > 30) || want >= 300 || t > secs) break;
            }
            const double want = keep * double(gated);
            if (few || i0.size() < 50) continue;
            std::vector<int> o(i0.size());
            for (size_t i = 0; i < o.size(); i++) o[i] = int(i);
            std::sort(o.begin(), o.end(), [&](int a, int b) { return s0[a] > s0[b]; });
            std::vector<uint64_t> best;
            std::vector<float> total, part;
            for (size_t i = 0; i < std::min(o.size(), std::max<size_t>(300, size_t(want))); i++) {
                best.push_back(i0[o[i]]);
                total.push_back(s0[o[i]]);
            }
            std::sort(s0.begin(), s0.end(), std::greater<float>());
            const size_t k = std::min(s0.size() - 1, size_t(want)), k1 = std::min(s0.size() / 10, size_t(30));
            // (a share too small for the time: an exponential tail)
            const float last =
                want >= 30 ? s0[k]
                : k1 < 3
                    ? s0[0]
                    : float(s0[k1] + (s0[k1] - s0[10 * k1 - 1]) * std::log(double(k1) / std::max(want, 1e-9)) / std::log(10.));
            // the way to the last level: what the later steps add in 99% of the best worlds themselves (in worlds of a
            // milder share they add less, and half of the best would be lost on the way)
            for (size_t s = 0; s + 1 < m; s++) {
                CudaSeq first;
                if (!first.init(std::vector<CudaSeqStep>(steps.begin(), steps.begin() + s + 1), scheme_of(P), 64) ||
                    !first.total(best, part))
                    return false;
                // (`way`: what all but that share of the best worlds have there themselves)
                if (P.seq_way > 0) {
                    std::vector<float> t = part;
                    std::sort(t.begin(), t.end());
                    level[s] = t[size_t(P.seq_way * double(t.size() - 1))];
                    continue;
                }
                std::vector<float> rest;
                for (size_t i = 0; i < best.size(); i++) rest.push_back(total[i] - part[i]);
                std::sort(rest.begin(), rest.end());
                level[s] = last - rest[size_t(.99 * double(rest.size() - 1))];
            }
            level[m - 1] = last;
            seq->levels(level);
            snprintf(b, sizeof b, "; levels moved by %+.2f (last %.2f) after %.3g gated worlds", double(last - made[m - 1]),
                     double(last), double(gated));
            text += b;
            return true;
        }
        level = made;
        seq->levels(level);
        fprintf(stderr, "seq: the levels could not be set from gated worlds: those of made-up ones stay\n");
        return true;
    }
    // all levels after the first, by the profile's shares: the exact octaves' (from up to 32768 worlds that pass, SECS
    // at most), then the first cut's and the worth's (from up to 8192)
    bool calibrate(Profile &P, GpuGate &gg, WorldWorth &ww, uint64_t block, double secs) {
        // (`quick` ends with the exact octaves; before a joint worth they are `every=2 exact=2`)
        if (P.joint_keep > 0 || P.cost_keep > 0) P.seq_quick = false;
        auto sample = [&](size_t want, std::vector<uint64_t> &i0, std::vector<float> &s0) {
            uint64_t g0 = 0;
            const auto t1 = std::chrono::steady_clock::now();
            i0.clear();
            s0.clear();
            for (uint64_t b = 0;
                 i0.size() < want && std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count() < secs;
                 b += block) {
                std::vector<uint64_t> i1;
                std::vector<float> s1;
                if (!feed(gg, b, block, i1, s1, g0) || ((!level2.empty() || joint_on) && !refine(i1, s1))) return false;
                i0.insert(i0.end(), i1.begin(), i1.end());
                s0.insert(s0.end(), s1.begin(), s1.end());
            }
            return true;
        };
        if (!relevel(P, gg, block, secs)) return false;
        std::vector<uint64_t> i0;
        std::vector<float> s0, w;
        level2.clear();
        exact.clear();
        char b[128];
        joint_on = false;
        if (P.joint_keep > 0 && P.worth_tilt != 0) {
            // (every=2: single octaves before the joint worth as well)
            if (P.seq_every > 1 && P.seq_keep2 > 0) {
                if (!init_exact(P, .15, size_t(std::max(1, P.seq_exact))) || !sample(32768, i0, s0)) return false;
                if (i0.size() < 200) exact.clear();
                else if (!set_levels2(i0, s0, P.seq_keep2)) return false;
            }
            if (!init_joint(P)) {
                fprintf(stderr,
                        "joint: not with these terms (one blur an octave, none more than four times as wide as the lead)\n");
                return false;
            }
            joint_on = false;
            if (!sample(32768, i0, s0)) return false;
            if (i0.size() < 200) {
                fprintf(stderr, "joint: too few worlds for its level: left out\n");
                return true;
            }
            if (!set_joint(i0, s0, P.joint_keep)) return false;
            joint_on = true;
            P.worth_keep = 0;
            P.worth_min = -1e30;
            P.first_sub = 0;
            second.reset();
            if (P.joint2_keep > 0 && !P.joint2_terms.empty()) {
                if (!init_second(P)) {
                    fprintf(stderr,
                            "joint2: not with these terms (one blur an octave, none more than four times as wide as the lead)\n");
                    return false;
                }
                // (without it: what the first one lets through)
                auto it = std::move(second);
                if (!sample(8192, i0, s0)) return false;
                second = std::move(it);
                if (i0.size() < 50) {
                    fprintf(stderr, "joint2: too few worlds for its level: left out\n");
                    second.reset();
                    return true;
                }
                if (!second->joint(i0, w)) return false;
                std::vector<float> t = w;
                std::sort(t.begin(), t.end(), std::greater<float>());
                second_level = t[std::min(t.size() - 1, size_t(P.joint2_keep * double(t.size())))];
                char c[160];
                snprintf(c, sizeof c, " >= %.3f (%.3g of %zu)", second_level, P.joint2_keep, t.size());
                text += "; then " + second->joint_text + c;
            }
            return true;
        }
        if (P.cost_keep > 0) {
            if (!init_cost(P)) {
                fprintf(stderr, "jointcost: not with these views\n");
                return false;
            }
            cost_trait = P.cost_trait;
            const auto t0 = std::chrono::steady_clock::now();
            if (!sample(32768, i0, s0) || i0.size() < 200) return false;
            const auto t2 = std::chrono::steady_clock::now();
            uint64_t c[3] = {};
            if (!seq->cost(i0, w, c)) return false;
            const double us =
                1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count() / double(i0.size());
            (void)t0;
            text += "; joint cost score, card less CPU:";
            for (size_t i = 0; i < 4; i++) {
                snprintf(b, sizeof b, " %.3f", double(w[i]) - cost_on_cpu(P, seed_of(P.scheme, i0[i])));
                text += b;
            }
            snprintf(b, sizeof b, "; %.2f us a world, %.0f and %.0f cells a stack, %.2g of the lists full", us,
                     .5 * double(c[0]) / double(i0.size()), .5 * double(c[1]) / double(i0.size()),
                     .5 * double(c[2]) / double(i0.size()));
            text += b;
            double mj = 0, vj = 0;
            for (float x : w) {
                mj += x;
                vj += double(x) * x;
            }
            mj /= double(w.size());
            vj = vj / double(w.size()) - mj * mj;
            for (size_t i = 0; i < w.size(); i++) w[i] += float(cost_trait * s0[i]);
            std::vector<float> t = w;
            std::sort(t.begin(), t.end(), std::greater<float>());
            level2.assign(1, t[std::min(t.size() - 1, size_t(P.cost_keep * double(t.size())))]);
            cost_on = true;
            snprintf(b, sizeof b, "; its spread %.3f; joint + %.2f x sum >= %.3f (%.3g of %zu)", std::sqrt(vj), cost_trait,
                     level2[0], P.cost_keep, t.size());
            text += b;
        } else if (P.seq_keep2 > 0) {
            if (!init_exact(P, .15, size_t(std::max(1, P.seq_exact))) || !sample(P.seq_quick ? 262144 : 32768, i0, s0))
                return false;
            if (i0.size() < 200) {
                fprintf(stderr, "seq: too few worlds for the exact octaves' levels: left out\n");
                exact.clear();
            } else if (!set_levels2(i0, s0, P.seq_keep2)) return false;
        }
        if (P.worth_tilt == 0 || (P.worth_keep <= 0 && (P.first_keep <= 0 || P.first_sub <= 0))) return true;
        if (!sample(8192, i0, s0)) return false;
        if (i0.size() > 8192) i0.resize(8192);
        if (i0.size() < 100) {
            fprintf(stderr, "worth: too few worlds for its levels: as given\n");
            return true;
        }
        auto cut = [&](double keep) {
            std::vector<float> t = w;
            std::sort(t.begin(), t.end(), std::greater<float>());
            const float v = t[std::min(t.size() - 1, size_t(keep * double(t.size())))];
            const size_t had = i0.size();
            size_t q = 0;
            for (size_t i = 0; i < had; i++)
                if (w[i] >= v) i0[q++] = i0[i];
            i0.resize(q);
            snprintf(b, sizeof b, " >= %.3f (%.3g of %zu)", v, keep, had);
            return v;
        };
        if (P.first_sub > 0 && P.first_keep > 0) {
            if (!ww.first(i0, w, float(P.worth_tilt), P.first_sub, P.first_terms)) {
                fprintf(stderr, "worth: the card's first cut does not take these terms or this step\n");
                P.first_sub = 0;
            } else {
                if (!add_traits(i0, w)) return false;
                P.first_min = cut(P.first_keep);
                text += std::string("; first cut") + b;
            }
        }
        if (P.worth_keep > 0) {
            ww.worth(i0, w, float(P.worth_tilt), P.worth_sub);
            if (!add_traits(i0, w)) return false;
            P.worth_min = cut(P.worth_keep);
            text += std::string("; worth") + b;
        }
        return true;
    }
    // the levels of the exact steps from worlds that pass the sequences
    bool set_levels2(const std::vector<uint64_t> &idx, const std::vector<float> &sum, double keep) {
        const size_t n = idx.size(), m = exact.size();
        std::vector<std::vector<float>> part(m);
        std::vector<float> d, v = sum;
        // the sums on the first cut's cells and on those that count; the first level is what 97% of the best 300 or
        // more have there, moved to the last level
        if (!step[1].empty()) {
            std::vector<float> c = sum;
            for (size_t s = 0; s < m; s++) {
                if (!seq->worth(int(s), idx, d, step[0][s])) return false;
                for (size_t i = 0; i < n; i++) c[i] += d[i];
                part[s] = c;
                if (!seq->worth(int(s), idx, d, step[1][s])) return false;
                for (size_t i = 0; i < n; i++) v[i] += d[i];
            }
            std::vector<float> t = v, miss;
            std::sort(t.begin(), t.end(), std::greater<float>());
            const float last = t[std::min(n - 1, size_t(keep * double(n)))],
                        from = t[std::min(n - 1, std::max<size_t>(300, size_t(keep * double(n))))];
            for (size_t i = 0; i < n; i++)
                if (v[i] >= from) miss.push_back(v[i] - c[i]);
            std::sort(miss.begin(), miss.end());
            level2.assign(1, last);
            level1 = last - miss[size_t(.97 * double(miss.size() - 1))];
            // (`way`: what all but that share of the best have after each octave of the first cut)
            way1.assign(m, -1e30f);
            std::string on;
            if (way > 0)
                for (size_t s = 0; s + 1 < m; s++) {
                    std::vector<float> w;
                    for (size_t i = 0; i < n; i++)
                        if (v[i] >= from) w.push_back(part[s][i]);
                    std::sort(w.begin(), w.end());
                    way1[s] = w[size_t(way * double(w.size() - 1))];
                    size_t in = 0;
                    for (const float x : part[s]) in += x >= way1[s];
                    char b[80];
                    snprintf(b, sizeof b, " %s >= %.2f (%.3g go on),", name(exact[s]).c_str(), way1[s], double(in) / double(n));
                    on += b;
                }
            size_t in = 0;
            for (const float x : c) in += x >= level1;
            char b[320];
            snprintf(b, sizeof b,
                     "; then exact, %.3g of these (from %zu): every %d cells%s >= %.2f (%.3g go on), every %d cells >= %.2f",
                     keep, n, step[0][0], on.c_str(), level1, double(in) / double(n), step[1][0], last);
            text += b;
            return true;
        }
        std::vector<std::vector<float>> quick[2];
        for (auto &q : quick) q.resize(m);
        for (size_t s = 0; s < m; s++) {
            for (int k = 0; k < 2; k++) {
                if (!seq->worth(int(s), idx, quick[k][s], k ? 4 : 2)) return false;
                for (size_t i = 0; i < n; i++) quick[k][s][i] += v[i];
            }
            if (!seq->worth(int(s), idx, d, every)) return false;
            for (size_t i = 0; i < n; i++) v[i] += d[i];
            part[s] = v;
        }
        level2.assign(m, 0);
        char b[160];
        if (!m) return true;
        std::vector<float> t = v;
        std::sort(t.begin(), t.end(), std::greater<float>());
        const float last = t[std::min(n - 1, size_t(keep * double(n)))];
        for (size_t s = 0; s < m; s++) {
            std::vector<float> rest;
            for (size_t i = 0; i < n; i++)
                if (v[i] >= last) rest.push_back(v[i] - part[s][i]);
            std::sort(rest.begin(), rest.end());
            level2[s] = s + 1 == m ? last : last - rest[size_t(.98 * double(rest.size() - 1))];
        }
        // an octave's first look: the level that 99.5% of the worlds reach that reach the full number's; worth it where
        // few enough of the others do (a look costs about .4 or .3 of the full number)
        look.assign(m, 1);
        look2.assign(m, 0);
        for (size_t s = 0; s < m; s++) {
            double best = 1;
            size_t in = 0;
            std::vector<char> ok(n, 1);
            for (size_t i = 0; i < n; i++) {
                for (size_t q = 0; q < s; q++) ok[i] &= part[q][i] >= level2[q];
                in += ok[i];
            }
            for (int k = every > 1; k < 2; k++) {
                std::vector<float> q;
                for (size_t i = 0; i < n; i++)
                    if (ok[i] && part[s][i] >= level2[s]) q.push_back(quick[k][s][i]);
                if (q.size() < 50) continue;
                std::sort(q.begin(), q.end());
                const float at = q[size_t(.005 * double(q.size()))];
                size_t go = 0;
                for (size_t i = 0; i < n; i++) go += ok[i] && quick[k][s][i] >= at;
                const double c = every > 1 ? .75 + double(go) / double(in) : (k ? .3 : .4) + double(go) / double(in);
                if (c < best) {
                    best = c;
                    look[s] = k ? 4 : 2;
                    look2[s] = at;
                }
            }
        }
        snprintf(b, sizeof b, "; then exact, %.3g of these (from %zu):", keep, n);
        text += b;
        for (size_t s = 0; s < m; s++) {
            size_t in = 0;
            for (size_t i = 0; i < n; i++) {
                bool ok = true;
                for (size_t q = 0; q < s && ok; q++) ok = part[q][i] >= level2[q];
                in += ok;
            }
            snprintf(b, sizeof b, " %s >= %.2f (%.3g get there)", name(exact[s]).c_str(), level2[s], double(in) / double(n));
            text += b;
            if (look[s] > 1) {
                snprintf(b, sizeof b, " after a look at every %s row and column", look[s] == 2 ? "second" : "fourth");
                text += b;
            }
        }
        return true;
    }
    // worlds that passed the sequences: those that reach the exact steps' levels stay, with their new sums
    bool refine(std::vector<uint64_t> &idx, std::vector<float> &sum) {
        std::vector<float> d;
        if (!step[1].empty()) {
            std::vector<float> from = sum, v = sum, own;
            size_t q = 0;
            for (size_t s = 0; s < exact.size() && !idx.empty(); s++) {
                if (!seq->worth(int(s), idx, d, step[0][s])) return false;
                const float least = s < way1.size() ? way1[s] : -1e30f;
                size_t k = 0;
                for (size_t i = 0; i < idx.size(); i++) {
                    const float x = v[i] + d[i];
                    if (x < least) continue;
                    idx[k] = idx[i];
                    from[k] = from[i];
                    v[k++] = x;
                }
                idx.resize(k);
                from.resize(k);
                v.resize(k);
            }
            for (size_t i = 0; i < idx.size(); i++)
                if (v[i] >= level1) {
                    idx[q++] = idx[i];
                    own.push_back(from[i]);
                }
            idx.resize(q);
            q = 0;
            for (size_t s = 0; s < exact.size() && !idx.empty(); s++) {
                if (!seq->worth(int(s), idx, d, step[1][s])) return false;
                for (size_t i = 0; i < idx.size(); i++) own[i] += d[i];
            }
            for (size_t i = 0; i < idx.size(); i++)
                if (own[i] >= level2[0]) {
                    idx[q] = idx[i];
                    own[q++] = own[i];
                }
            idx.resize(q);
            own.resize(q);
            sum.swap(own);
            return true;
        }
        for (size_t s = 0; s < exact.size() && s < level2.size() && !idx.empty(); s++) {
            size_t q = 0;
            if (look[s] > 1) {
                if (!seq->worth(int(s), idx, d, look[s])) return false;
                for (size_t i = 0; i < idx.size(); i++)
                    if (sum[i] + d[i] >= look2[s]) {
                        idx[q] = idx[i];
                        sum[q++] = sum[i];
                    }
                idx.resize(q);
                sum.resize(q);
                if (!q) break;
            }
            if (!seq->worth(int(s), idx, d, every)) return false;
            q = 0;
            for (size_t i = 0; i < idx.size(); i++) {
                const float v = sum[i] + d[i];
                if (v >= level2[s]) {
                    idx[q] = idx[i];
                    sum[q++] = v;
                }
            }
            idx.resize(q);
            sum.resize(q);
        }
        if (idx.empty()) return true;
        if (cost_on) {
            if (!seq->cost(idx, d)) return false;
            size_t q = 0;
            for (size_t i = 0; i < idx.size(); i++) {
                const float v = d[i] + float(cost_trait) * sum[i];
                if (v >= level2[0]) {
                    idx[q] = idx[i];
                    sum[q++] = v;
                }
            }
            idx.resize(q);
            sum.resize(q);
            return true;
        }
        if (joint_on) {
            std::vector<float> h, b, d1, b1;
            if (!seq->joint(0, idx, d, h) || (joint_two && !seq->joint(2, idx, d1, h))) return false;
            size_t q = 0;
            for (size_t i = 0; i < idx.size(); i++)
                if (first_joint(d[i], h[i], sum[i]) >= joint_first ||
                    (joint_two && first_joint(d1[i], h[i], sum[i]) >= joint_first)) {
                    idx[q] = idx[i];
                    if (joint_two) d1[q] = d1[i];
                    sum[q++] = d[i];
                }
            idx.resize(q);
            sum.resize(q);
            if (!q) return true;
            if (!seq->joint(1, idx, b, h) || (joint_two && !seq->joint(3, idx, b1, h))) return false;
            for (size_t i = 0; i < idx.size(); i++) b[i] = joint_two ? both(sum[i] + b[i], d1[i] + b1[i]) : sum[i] + b[i];
            if (!add_traits(idx, b)) return false;
            q = 0;
            for (size_t i = 0; i < idx.size(); i++)
                if (b[i] >= joint_level) {
                    idx[q] = idx[i];
                    sum[q++] = b[i];
                }
            idx.resize(q);
            sum.resize(q);
            if (second && q) {
                if (!second->joint(idx, d)) return false;
                q = 0;
                for (size_t i = 0; i < idx.size(); i++)
                    if (d[i] >= second_level) {
                        idx[q] = idx[i];
                        sum[q++] = d[i];
                    }
                idx.resize(q);
                sum.resize(q);
            }
            return true;
        } // (the sum is then the joint worth)
        return true;
    }
    // what the screens cost while the card has nothing else to do, in s: a seed of the gate, a gated world of the
    // sequences, a world that passes them of the exact octaves or the joint worth (some .8 s in all).
    // The card's own shares (cardbusy.h) halve the time wherever two kernels overlap, so a long gate looks cheap beside
    // short kernels: a profiler saw 62% where they said 23%
    double price[3] = {};
    // (of the variance: an octave with less is left out of the joint worth)
    double joint_least = .002;
    bool prices(GpuGate &gg, uint64_t block) {
        auto since = [](std::chrono::steady_clock::time_point t) {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
        };
        price[0] = price[1] = price[2] = 0;
        uint64_t at = 1ull << 40, n = 0;
        auto t = std::chrono::steady_clock::now();
        for (uint64_t part = block; since(t) < .2;) {
            uint32_t found = 0;
            if (!gg.g.run_card(at, part, found)) {
                if (CudaGate::failed()) return false;
                if (part < 1024) return true;
                part /= 2;
                t = std::chrono::steady_clock::now();
                n = 0;
                continue;
            }
            at += part;
            n += part;
        }
        price[0] = since(t) / double(n);
        std::vector<uint64_t> i1;
        std::vector<float> s1;
        uint64_t gated = 0;
        n = 0;
        at = 1ull << 41;
        t = std::chrono::steady_clock::now();
        while (since(t) < .3) {
            if (!feed(gg, at, block, i1, s1, gated)) return false;
            at += block;
            n += block;
        }
        if (gated) price[1] = std::max(0., since(t) - double(n) * price[0]) / double(gated);
        if ((level2.empty() && !joint_on) || i1.size() < 64) return true;
        if (i1.size() > 65536) {
            i1.resize(65536);
            s1.resize(65536);
        }
        n = 0;
        t = std::chrono::steady_clock::now();
        while (since(t) < .2) {
            std::vector<uint64_t> i2 = i1;
            std::vector<float> s2 = s1;
            if (!refine(i2, s2)) return false;
            n += i1.size();
        }
        price[2] = since(t) / double(n);
        return true;
    }
    // indices [b, b + n) through the gate and the sequences without leaving the card; false: the card failed
    bool feed(GpuGate &gg, uint64_t b, uint64_t n, std::vector<uint64_t> &out, std::vector<float> &sum, uint64_t &gated) {
        uint32_t found = 0;
        const uint64_t *on_card = gg.g.run_card(b, n, found);
        if (CudaGate::failed()) return false;
        // (halves where the gate's buffer overflows)
        if (!on_card) return feed(gg, b, n / 2, out, sum, gated) && feed(gg, b + n / 2, n - n / 2, out, sum, gated);
        gated += found;
        std::vector<uint64_t> in;
        for (uint32_t q = 0; q < found; q += CAP)
            if (!seq->run(on_card + q, std::min(CAP, found - q), out, sum, in)) return false;
        return true;
    }
};
}
