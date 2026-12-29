#include <iostream>
#include <krausflow/kraus.hpp>
int main() {
    using namespace krausflow;
    // Reset the low bit and apply Pauli Y on the high bit.
    Channel reset{Matrix{1., 0., 0., 0.}, Matrix{0., 1., 0., 0.}};
    std::complex<double> i{0., 1.};
    KrausLayer layer({reset, Channel{Matrix{0., -i, i, 0.}}});
    std::vector<std::complex<double>> psi{0., 1., 0., 0.};
    auto result = layer.apply(psi, {.8, .1});
    std::cout << "Reset outcome " << result.outcomes[0] << ", amplitude at |10> " << psi[2] << '\n';
    return result.fused && result.outcomes[0] == 1 && psi[2] == i ? 0 : 1;
}
