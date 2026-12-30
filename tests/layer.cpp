#include "diagnostics.hpp"

#include <cmath>
#include <iostream>
#include <krausflow/kraus.hpp>
#include <vector>

int main() try {
    using namespace krausflow;
    const double s = std::sqrt(.5);
    const Matrix identity{1., 0., 0., 1.}, flip{0., 1., 1., 0.};
    const Matrix plus{s, s, 0., 0.}, minus{s, -s, 0., 0.};
    const std::complex<double> i{0., 1.};
    const Channel trio{Matrix{s, 0., 0., s}, Matrix{0., -.5 * i, .5 * i, 0.},
                       Matrix{.5, 0., 0., -.5}};
    for (unsigned n = 1; n <= KF_MAX_SITES; ++n) {
        std::vector<Channel> channels(n, trio);
        std::vector<double> draws(n, .6);
        std::vector<std::complex<double>> psi(1u << n);
        psi[0] = 1.;
        auto record = KrausLayer(channels).apply(psi, draws);
        if (!record.fused || !(std::abs(psi.back() - std::pow(i, int(n))) <= 1e-12))
            return fail("Pauli layer at ", n, " sites: expected fused path and final amplitude ",
                        std::pow(i, int(n)), ", got fused=", record.fused,
                        ", amplitude=", psi.back());
        for (unsigned q = 0; q < n; ++q)
            if (record.outcomes[q] != 1)
                return fail("Pauli layer at ", n, " sites: expected outcome 1 on bit ", q, ", got ",
                            record.outcomes[q]);
        channels[0] = Channel{plus, minus};
        auto result = KrausLayer(channels).apply(psi, draws);
        if (result.fused || result.outcomes[0] != 1 || !(std::abs(std::abs(psi[0]) - 1) <= 1e-12))
            return fail(
                "X measurement at ", n,
                " sites: expected sequential path, outcome 1 and unit magnitude, got fused=",
                result.fused, ", outcome=", result.outcomes[0], ", psi[0]=", psi[0]);
    }
    std::vector<std::complex<double>> x{0., 1.};
    try {
        KrausLayer({Channel{identity, flip}}).apply(x, {.1});
        return fail("accepted a non-trace-preserving channel");
    } catch (const std::invalid_argument&) {
        if (x[1] != 1.)
            return fail("rejected channel changed psi[1] from 1 to ", x[1]);
    }
    uint32_t count = 2, label = 91;
    int path = 17;
    double u = .5;
    double data[] = {1., 0., 0., 0.};
    int status = kf_apply(data, 2, data, 0, &count, &u, 1, &label, &path);
    if (status != KF_CHANNEL || label != 91 || path != 17 || data[0] != 1.)
        return fail("missing operators: expected KF_CHANNEL and untouched outputs, got ",
                    kf_message(status), ", label=", label, ", path=", path, ", state[0]=", data[0]);
    double tiny[] = {1., 0., 0., 2e-162};
    u = 0.;
    for (const auto& jump : {Matrix{0., 1., 0., 0.}, Matrix{0., .8, 0., .6}}) {
        const std::vector<std::complex<double>> ops{jump[0], jump[1], jump[2], jump[3],
                                                    1.,      0.,      0.,      0.};
        const auto* raw = reinterpret_cast<const double*>(ops.data());
        status = kf_apply(tiny, 2, raw, 2, &count, &u, 1, &label, &path);
        if (status != KF_STATE || label != 91 || path != 17 || tiny[0] != 1. || tiny[3] != 2e-162)
            return fail(jump[3] == 0. ? "fused" : "sequential",
                        " subnormal branch: expected KF_STATE and untouched outputs, got ",
                        kf_message(status), ", label=", label, ", path=", path, ", state=", tiny[0],
                        ", ", tiny[3], "i");
    }
    std::cout << "Layer checks passed at widths 1 through 18\n";
    return EXIT_SUCCESS;
} catch (const std::exception& error) {
    return fail("unexpected layer exception: ", error.what());
}
