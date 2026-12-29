// Compare the fused kernel to direct specialized per-bit C++ with identical draws.
// Build both translation units together with clang++ -O3 -std=c++17.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <krausflow/damping.hpp>
#include <random>
#include <stdexcept>
#include <vector>
using State = std::vector<std::complex<double>>;
using Real = std::vector<double>;
using Clock = std::chrono::steady_clock;

// For a normalized input, only the excited half contributes to a jump.
// Combine normalization with applying K0 or K1. No workspace or per-gate copy.
std::uint32_t sequential(State& psi, const Real& p, const Real& u) {
    std::uint32_t mask = 0;
    for (unsigned q = 0; q < p.size(); ++q) {
        if (p[q] == 0)
            continue;
        const size_t s = 1u << q;
        double e = 0;
        for (size_t base = 0; base < psi.size(); base += 2 * s)
            for (size_t j = base; j < base + s; ++j)
                e += std::norm(psi[j + s]);
        if (u[q] < p[q] * e) {
            mask |= 1u << q;
            const double a = 1 / std::sqrt(e);
            for (size_t base = 0; base < psi.size(); base += 2 * s)
                for (size_t j = base; j < base + s; ++j) {
                    psi[j] = psi[j + s] * a;
                    psi[j + s] = 0.;
                }
        } else {
            const double a = 1 / std::sqrt(1 - p[q] * e);
            const double b = std::sqrt(1 - p[q]) * a;
            for (size_t base = 0; base < psi.size(); base += 2 * s)
                for (size_t j = base; j < base + s; ++j) {
                    psi[j] *= a;
                    psi[j + s] *= b;
                }
        }
    }
    return mask;
}
double median(Real x) {
    std::sort(x.begin(), x.end());
    return (x[(x.size() - 1) / 2] + x[x.size() / 2]) / 2;
}

int main() {
    constexpr unsigned n = 18, N = 1u << n, count = 4, rounds = 12;
    std::mt19937_64 rng(3012);
    std::normal_distribution<double> gaussian;
    std::uniform_real_distribution<double> uniform;
    State psi(N);
    double norm = 0;
    for (auto& a : psi) {
        a = {gaussian(rng), gaussian(rng)};
        norm += std::norm(a);
    }
    for (auto& a : psi)
        a /= std::sqrt(norm);
    std::cout << "active,rep,sequential_ms,fused_ms,paired_ratio,max_error,jumps\n";
    for (unsigned k : {1, 2, 4, 8, 16}) {
        Real p(n, 0.);
        // A nested subset of the alpha-2 loss profile. Bits 1 and 9 are protected.
        const unsigned order[] = {8, 0, 17, 4, 12, 2, 6, 14, 3, 5, 7, 10, 11, 13, 15, 16};
        for (unsigned j = 0; j < k; j++) {
            auto q = order[j];
            p[q] = -std::expm1(-.15 * .05) * (.5 + q / 17.);
        }
        Real seq, fused, ratios;
        for (int r = -2; r < int(rounds); r++) {
            std::vector<Real> draws(count, Real(n));
            for (auto& row : draws)
                for (auto& u : row)
                    u = uniform(rng);
            std::vector<State> x[2];
            std::uint32_t masks[2][count]{};
            double ms[2];
            for (int pass = 0; pass < 2; pass++) {
                const int impl = (r + 2 + pass) % 2;
                x[impl].assign(count, psi);
                const auto t = Clock::now();
                for (unsigned i = 0; i < count; i++) {
                    masks[impl][i] = impl ? krausflow::damp_sites(x[impl][i], p, draws[i])
                                          : sequential(x[impl][i], p, draws[i]);
                }
                ms[impl] =
                    std::chrono::duration<double, std::milli>(Clock::now() - t).count() / count;
            }
            double error = 0;
            unsigned jumps = 0;
            for (unsigned i = 0; i < count; ++i) {
                if (masks[0][i] != masks[1][i])
                    throw std::runtime_error("jump mismatch");
                jumps += __builtin_popcount(masks[0][i]);
                for (unsigned j = 0; j < N; j++) {
                    const double err = std::abs(x[0][i][j] - x[1][i][j]);
                    if (!(err < 2e-12))
                        throw std::runtime_error("amplitude mismatch");
                    error = std::max(error, err);
                }
            }
            if (r >= 0) {
                seq.push_back(ms[0]);
                fused.push_back(ms[1]);
                ratios.push_back(ms[0] / ms[1]);
                std::cout << std::setprecision(10) << k << "," << r << "," << ms[0] << "," << ms[1]
                          << "," << ratios.back() << "," << error << "," << jumps << "\n";
            }
        }
        std::cerr << k << " active, median sequential " << median(seq) << " ms, fused "
                  << median(fused) << " ms, paired ratio " << median(ratios) << "\n";
    }
}
