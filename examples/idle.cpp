#include <krausflow/damping.hpp>

#include <cmath>
#include <iostream>
#include <vector>

int main() {
    // A host simulator owns the state |111> and the replayable uniforms.
    std::vector<std::complex<double>> state(8);
    state[7] = {0., 1.};
    const std::vector<double> draws{0.1, 0., 0.9};
    const double duration_us = 8.;
    const std::vector<double> losses{-std::expm1(-duration_us / 35.), 0.,
                                     -std::expm1(-duration_us / 80.)};

    const auto jumps = krausflow::damp_sites(state, losses, draws);
    std::cout << "jump mask " << jumps << ", amplitude at |110> " << state[6] << '\n';
    return jumps == 1 && std::abs(state[6] - std::complex<double>{0., 1.}) < 1e-14 ? 0 : 1;
}
