#include <krausflow/damping.hpp>

#include <cmath>
#include <iostream>
#include <random>
#include <vector>

int main() {
    if (kf_abi_version() != KF_ABI_VERSION)
        return 1;
    uint32_t mask = 23;
    if (kf_damp(nullptr, 2, 0, nullptr, 1, -1, &mask) != KF_SHAPE || mask != 23)
        return 2;
    double z[] = {0., 0., 1., 0.};
    const double p = .2, u = 1.;
    if (kf_damp_sites(z, 2, &p, &u, 1, &mask) != KF_DRAW || mask != 23 || z[2] != 1.)
        return 6;
    if (kf_damp_sites(z, 2, &p, &u, SIZE_MAX, &mask) != KF_SHAPE || mask != 23)
        return 7;
    if (kf_damp_sites(z, 2, nullptr, &u, 1, &mask) != KF_SHAPE || mask != 23)
        return 8;
    // A subnormal squared norm loses too much precision for normalization.
    // The ABI must leave both the input and output mask untouched.
    double tiny[] = {1., 0., 0., 2e-162};
    const double complete = 1., force = 0.;
    if (kf_damp_sites(tiny, 2, &complete, &force, 1, &mask) != KF_STATE || mask != 23 ||
        tiny[0] != 1. || tiny[3] != 2e-162)
        return 9;
    // On |000> + i|111>, a jump on bit zero guarantees bit two is excited.
    // Its conditional jump threshold is 0.7, twice its original marginal.
    const double a = std::sqrt(0.5);
    std::vector<std::complex<double>> ghz(8);
    ghz.front() = a;
    ghz.back() = {0., a};
    const std::vector<double> losses{.4, 0., .7};
    try {
        krausflow::damp_sites(ghz, losses, {0., 0.});
        return 10;
    } catch (const std::invalid_argument&) {
        if (ghz.front() != a || ghz.back().imag() != a)
            return 11;
    }
    const auto branch = krausflow::damp_sites(ghz, losses, {.1, 0., .5});
    if (branch != 5 || std::abs(ghz[2] - std::complex<double>{0., 1.}) > 1e-14)
        return 12;

    std::mt19937_64 engine(2685);
    std::normal_distribution<double> normal;
    std::uniform_real_distribution<double> uniform;
    unsigned checked = 0;
    for (int n = 1; n <= KF_MAX_SITES; ++n) {
        std::vector<std::complex<double>> state(1u << n);
        for (int ref = -1; ref < n; ++ref) {
            std::vector<double> draws(n - (ref >= 0));
            for (double loss : {0., 1e-14, .03, .5, .99999, 1.}) {
                double total = 0;
                for (auto& z : state) {
                    z = {normal(engine), normal(engine)};
                    total += std::norm(z);
                }
                for (auto& z : state)
                    z /= std::sqrt(total);
                for (auto& draw : draws)
                    draw = uniform(engine);
                auto other = state;
                std::vector<double> losses(n, loss), full_draws = draws;
                if (ref >= 0) {
                    losses[ref] = 0;
                    full_draws.insert(full_draws.begin() + ref, 0.);
                }
                const auto site_jumps = krausflow::damp_sites(other, losses, full_draws);
                const auto jumps = krausflow::damp(state.data(), state.size(), loss, draws.data(),
                                                   draws.size(), ref);
                if (state != other || jumps != site_jumps)
                    return 9;
                const unsigned skip = ref < 0 ? 0u : 1u << ref;
                if ((jumps & skip) || (loss == 0 && jumps))
                    return 3;
                total = 0;
                for (unsigned i = 0; i < state.size(); ++i) {
                    if (((i & jumps) || (loss == 1 && (i & ~skip))) && state[i] != 0.)
                        return 4;
                    total += std::norm(state[i]);
                }
                if (!(std::abs(total - 1) < 1e-12))
                    return 5;
                ++checked;
            }
        }
    }
    std::cout << checked << " cases passed\n";
}
