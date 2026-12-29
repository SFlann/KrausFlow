#include <array>
#include <cmath>
#include <iostream>
#include <krausflow/damping.hpp>

int main() {
    std::array<std::complex<double>, 4> psi{std::sqrt(0.5), 0., 0., std::sqrt(0.5)};
    const double draw = 0.1;
    const auto jumps = krausflow::damp(psi.data(), psi.size(), 0.4, &draw, 1, 1);
    std::cout << "jump mask " << jumps << ", amplitude at |10> " << psi[2] << '\n';
    return jumps == 1 && std::abs(psi[2] - 1.) < 1e-14 ? 0 : 1;
}
