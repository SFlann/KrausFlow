// Optional host for the external IAI-USTC QRAM-Simulator. No routing, implicit
// groups or predicted branches. One coherent column spans the 14 tree bits.
#include <algorithm>
#include <array>
#include <bitset>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <krausflow/damping.hpp>
#include <numeric>
#include <qram_circuit_qubit.h>
#include <random>
#include <vector>

using namespace qram_simulator::qram_qubit;
using Wave = std::vector<std::complex<double>>;
using Clock = std::chrono::steady_clock;
constexpr unsigned bits = 14, dim = 1u << bits;
using Reals = std::vector<double>;

void import_column(QRAMCircuit& circuit, const Wave& x) {
    circuit.branch_groups.emplace_back(0);
    auto& group = circuit.branch_groups.front();
    group.branch_probs = {1.};
    group.branches.emplace_back(0, 1, static_cast<qram_simulator::bus_t>(0));
    auto& column = group.branches.front();
    column.system_states.clear();
    for (size_t i = 0; i < x.size(); ++i) {
        if (x[i] == 0.)
            continue;
        column.system_states.emplace_back(0, 1);
        auto& row = column.system_states.back();
        row.amplitude = x[i];
        for (unsigned b = 0; b < bits; ++b)
            if (i & (1u << b))
                row.state.nz_elements.insert(b);
    }
    column.system_states_sz = column.system_states.size();
    circuit.valid_branch_group_view = {&group};
}

Wave export_column(QRAMCircuit& circuit) {
    Wave out(dim);
    auto& column = circuit.branch_groups.front().branches.front();
    for (auto it = column.iterbeg(); it != column.iterend(); ++it) {
        size_t x = 0;
        for (auto b : it->state.nz_elements)
            x |= size_t{1} << b;
        out.at(x) += it->amplitude;
    }
    return out;
}

// Independent dense implementation of the auxiliary-basis construction.
// Draw a latent basis index only if there are candidates. Keep the coherent
// input for the selected product map. Equal loss lets us use a popcount table.
unsigned auxiliary(Wave& x, double p, unsigned candidates, double draw) {
    unsigned jumps = 0;
    if (candidates) {
        double cumulative = 0;
        for (unsigned i = 0; i < dim; ++i) {
            cumulative += std::norm(x[i]);
            if (draw < cumulative) {
                jumps = i & candidates;
                break;
            }
        }
    }
    double table[bits + 1] = {1.};
    for (unsigned q = 1; q <= bits; ++q)
        table[q] = table[q - 1] * std::sqrt(1 - p);
    double norm = 0;
    for (unsigned i = 0; i < dim; ++i) {
        if ((i & jumps) == jumps) {
            auto dst = i ^ jumps;
            x[dst] = x[i] * table[std::bitset<bits>(dst).count()];
            norm += std::norm(x[dst]);
        }
        if (jumps)
            x[i] = 0;
    }
    const double scale = 1 / std::sqrt(norm);
    for (auto& z : x)
        z *= scale;
    return jumps;
}

// All inputs include the all-ones word, so the OR of surviving words
// identifies all jumped bits. Replay that branch by independent local maps.
double check(const Wave& input, const Wave& output, double p) {
    unsigned occupied = 0;
    for (unsigned i = 0; i < dim; ++i)
        if (output[i] != 0.)
            occupied |= i;
    auto ref = input;
    for (unsigned s = 1; s < dim; s *= 2)
        for (unsigned j = 0; j < dim; ++j)
            if (!(j & s)) {
                if (occupied & s)
                    ref[j + s] *= std::sqrt(1 - p);
                else {
                    ref[j] = ref[j + s];
                    ref[j + s] = 0.;
                }
            }
    double norm = 0, error = 0;
    for (auto z : ref)
        norm += std::norm(z);
    for (unsigned i = 0; i < dim; ++i) {
        double delta = std::abs(ref[i] / std::sqrt(norm) - output[i]);
        if (!(delta < 1e-10))
            throw std::runtime_error("branch replay failed");
        error = std::max(error, delta);
    }
    return error;
}

int main() {
    std::mt19937_64 rng(472);
    qram_simulator::random_engine::set_seed(472);
    std::uniform_real_distribution<double> u;
    std::normal_distribution<double> normal;
    std::cout << std::setprecision(12);
    for (unsigned support : {4, 16, 64, 256, 1024, 4096, 16384}) {
        std::vector<unsigned> words(dim);
        std::iota(words.begin(), words.end(), 0);
        std::shuffle(words.begin(), words.end() - 1, rng);
        Wave x(dim);
        double norm = 0;
        for (unsigned j = 0; j < support; ++j) {
            auto& z = x[words[dim - 1 - j]];
            z = {normal(rng), normal(rng)};
            norm += std::norm(z);
        }
        for (auto& z : x)
            z /= std::sqrt(norm);
        for (double p : {.01, .25}) {
            Reals loss(bits, p), draws(bits);
            for (int r = -3; r < 48; ++r) {
                unsigned mask = 0;
                std::vector<size_t> candidates;
                for (unsigned j = 0; j < bits; ++j)
                    if ((draws[j] = u(rng)) < p) {
                        mask |= 1u << j;
                        candidates.push_back(j);
                    }
                auto a = x, b = x;
                QRAMCircuit circuit(3, 1);
                import_column(circuit, x);
                double aux = u(rng), us[3];
                for (int k = 0; k < 3; ++k) {
                    int impl = (r + 3 + k) % 3;
                    auto start = Clock::now();
                    if (impl == 0)
                        krausflow::damp_sites(a, loss, draws);
                    if (impl == 1)
                        auxiliary(b, p, mask, aux);
                    if (impl == 2)
                        circuit.run_damping_layer(candidates, 1, p);
                    us[impl] =
                        std::chrono::duration<double, std::micro>(Clock::now() - start).count();
                }
                double err =
                    std::max({check(x, a, p), check(x, b, p), check(x, export_column(circuit), p)});
                if (r >= 0)
                    std::cout << support << ' ' << p << ' ' << r << ' ' << candidates.size() << ' '
                              << us[0] << ' ' << us[1] << ' ' << us[2] << ' ' << err << '\n';
            }
        }
    }
}
