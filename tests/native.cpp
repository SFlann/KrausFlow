#include "diagnostics.hpp"
#include <krausflow/damping.hpp>

#include <cmath>
#include <iostream>
#include <random>
#include <vector>

int main() try {
    if (kf_abi_version() != KF_ABI_VERSION)
        return fail("ABI version ", kf_abi_version(), ", expected ", KF_ABI_VERSION);
    uint32_t mask = 23;
    int status = kf_damp(nullptr, 2, 0, nullptr, 1, -1, &mask);
    if (status != KF_SHAPE || mask != 23)
        return fail("null state: expected KF_SHAPE and untouched mask, got ", kf_message(status),
                    ", mask=", mask);
    double z[] = {0., 0., 1., 0.};
    const double p = .2, u = 1.;
    status = kf_damp_sites(z, 2, &p, &u, 1, &mask);
    if (status != KF_DRAW || mask != 23 || z[2] != 1.)
        return fail("draw equal to one: expected KF_DRAW and untouched outputs, got ",
                    kf_message(status), ", mask=", mask, ", excited=", z[2]);
    status = kf_damp_sites(z, 2, &p, &u, SIZE_MAX, &mask);
    if (status != KF_SHAPE || mask != 23 || z[2] != 1.)
        return fail("oversized site count: expected KF_SHAPE and untouched outputs, got ",
                    kf_message(status), ", mask=", mask, ", excited=", z[2]);
    status = kf_damp_sites(z, 2, nullptr, &u, 1, &mask);
    if (status != KF_SHAPE || mask != 23 || z[2] != 1.)
        return fail("null losses: expected KF_SHAPE and untouched outputs, got ",
                    kf_message(status), ", mask=", mask, ", excited=", z[2]);
    // A subnormal squared norm loses too much precision for normalization.
    // The ABI must leave both the input and output mask untouched.
    double tiny[] = {1., 0., 0., 2e-162};
    const double complete = 1., force = 0.;
    status = kf_damp_sites(tiny, 2, &complete, &force, 1, &mask);
    if (status != KF_STATE || mask != 23 || tiny[0] != 1. || tiny[3] != 2e-162)
        return fail("subnormal branch: expected KF_STATE and untouched outputs, got ",
                    kf_message(status), ", mask=", mask, ", state=", tiny[0], ", ", tiny[3], "i");
    // On |000> + i|111>, a jump on bit zero guarantees bit two is excited.
    // Its conditional jump threshold is 0.7, twice its original marginal.
    const double a = std::sqrt(0.5);
    std::vector<std::complex<double>> ghz(8);
    ghz.front() = a;
    ghz.back() = {0., a};
    const std::vector<double> losses{.4, 0., .7};
    try {
        krausflow::damp_sites(ghz, losses, {0., 0.});
        return fail("GHZ: accepted two draws for three sites");
    } catch (const std::invalid_argument&) {
        if (ghz.front() != a || ghz.back().imag() != a)
            return fail("GHZ: rejected draw count changed the state");
    }
    const auto branch = krausflow::damp_sites(ghz, losses, {.1, 0., .5});
    if (branch != 5 || !(std::abs(ghz[2] - std::complex<double>{0., 1.}) <= 1e-14))
        return fail("GHZ: expected mask 5 and psi[2]=i, got mask=", branch, ", psi[2]=", ghz[2]);

    std::mt19937_64 engine(2685);
    std::normal_distribution<double> normal;
    std::uniform_real_distribution<double> uniform;
    unsigned checked = 0;
    for (int n = 1; n <= KF_MAX_SITES; ++n) {
        std::vector<std::complex<double>> state(1u << n);
        for (int ref = -1; ref < n; ++ref) {
            std::vector<double> draws(n - (ref >= 0));
            for (double loss : {0., 1e-14, .03, .5, .99999, 1.}) {
                const auto failure = [&](const auto&... message) {
                    return fail("damping case ", checked + 1, " (seed=2685, sites=", n,
                                ", reference=", ref, ", loss=", loss, "): ", message...);
                };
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
                if (jumps != site_jumps)
                    return failure("compact mask=", jumps, ", per-site mask=", site_jumps);
                const unsigned skip = ref < 0 ? 0u : 1u << ref;
                if ((jumps & skip) || (loss == 0 && jumps))
                    return failure("unexpected jump on a protected bit, mask=", jumps);
                total = 0;
                for (unsigned i = 0; i < state.size(); ++i) {
                    if (state[i] != other[i])
                        return failure("psi[", i, "] compact=", state[i], ", per-site=", other[i]);
                    if (((i & jumps) || (loss == 1 && (i & ~skip))) && state[i] != 0.)
                        return failure("expected zero at psi[", i, "], got ", state[i],
                                       ", mask=", jumps);
                    total += std::norm(state[i]);
                }
                if (!(std::abs(total - 1) < 1e-12))
                    return failure("expected squared norm 1, got ", total, ", mask=", jumps);
                ++checked;
            }
        }
    }
    std::cout << checked << " cases passed\n";
    return EXIT_SUCCESS;
} catch (const std::exception& error) {
    return fail("unexpected damping exception: ", error.what());
}
