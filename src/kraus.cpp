#include <krausflow/damping.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <memory>
#include <vector>

namespace {
using C = std::complex<double>;
using Matrix = std::array<C, 4>;
using Labels = std::array<uint32_t, KF_MAX_SITES>;

C load(const double* x, size_t i) {
    return {x[2 * i], x[2 * i + 1]};
}
void store(double* x, size_t i, C z) {
    x[2 * i] = z.real();
    x[2 * i + 1] = z.imag();
}

Matrix read_op(const double* ops, size_t j) {
    const double* p = ops + 8 * j;
    return {load(p, 0), load(p, 1), load(p, 2), load(p, 3)};
}

bool diagonal(const Matrix& k) {
    return k[1] == 0. && k[2] == 0.;
}

struct Layer {
    const double* ops;
    const uint32_t* counts;
    const double* draws;
    size_t n;
    bool fused = true;
    Labels labels{};

    int validate(size_t total) {
        size_t offset = 0;
        for (size_t q = 0; q < n; ++q) {
            if (!(draws[q] >= 0 && draws[q] < 1))
                return KF_DRAW;
            if (!counts[q] || counts[q] > total - offset)
                return KF_CHANNEL;
            double a = 0, b = 0;
            C overlap{};
            for (size_t j = 0; j < counts[q]; ++j) {
                auto k = read_op(ops, offset++);
                a += std::norm(k[0]) + std::norm(k[2]);
                b += std::norm(k[1]) + std::norm(k[3]);
                overlap += std::conj(k[0]) * k[1] + std::conj(k[2]) * k[3];
                // Exact structural zeros only. Tiny rotations must keep their phase.
                fused &= diagonal(k) || (k[0] == 0. && k[3] == 0.);
            }
            if (!(std::abs(a - 1) <= 1e-12 && std::abs(b - 1) <= 1e-12 &&
                  std::abs(overlap) <= 1e-12))
                return KF_CHANNEL;
        }
        return offset == total ? KF_OK : KF_CHANNEL;
    }

    // Select by inverse CDF. Roundoff at the upper endpoint must never
    // select a trailing zero operator.
    template <class Weight> Matrix select(size_t q, size_t offset, double total, Weight weight) {
        double target = draws[q] * total;
        for (size_t j = 0; j < counts[q]; ++j) {
            const auto k = read_op(ops, offset + j);
            const double p = weight(k);
            if (p > 0) {
                labels[q] = static_cast<uint32_t>(j);
                if (target < p)
                    break;
                target -= p;
            }
        }
        return read_op(ops, offset + labels[q]);
    }
};

// A selected partial permutation maps i to i XOR flip, weighted by one
// complex coefficient per source bit. Split the product into two short
// tables to avoid touching an extra full complex vector.
struct Products {
    static constexpr size_t capacity = size_t{1} << ((KF_MAX_SITES + 1) / 2);
    std::array<C, capacity> lo{}, hi{};
    size_t split, flip = 0;

    explicit Products(size_t n) : split(n / 2) { lo[0] = hi[0] = 1.; }

    void append(size_t q, C a, C b, bool swap) {
        if (swap)
            flip |= size_t{1} << q;
        auto& t = q < split ? lo : hi;
        const size_t width = size_t{1} << (q < split ? q : q - split);
        for (size_t i = 0; i < width; ++i) {
            t[i + width] = t[i] * b;
            t[i] *= a;
        }
    }

    C factor(size_t i) const { return lo[i & ((size_t{1} << split) - 1)] * hi[i >> split]; }

    void apply(double* state, size_t size, double scale) {
        for (size_t i = 0; i < (size_t{1} << split); ++i)
            lo[i] *= scale;
        for (size_t i = 0; i < size; ++i) {
            const size_t other = i ^ flip;
            if (other < i)
                continue;
            const C out = load(state, i) * factor(i);
            if (i != other)
                store(state, i, load(state, other) * factor(other));
            store(state, other, out);
        }
    }
};

int contract(Layer& layer, double* state, size_t size) {
    std::unique_ptr<double[]> mass(new double[size]);
    double norm = 0;
    for (size_t i = 0; i < size; ++i)
        norm += mass[i] = std::norm(load(state, i));
    if (!(std::abs(norm - 1) <= 1e-9))
        return KF_STATE;

    Products product(layer.n);
    size_t offset = 0, width = size;
    for (size_t q = 0; q < layer.n; ++q, width /= 2) {
        double g = 0, e = 0;
        for (size_t i = 0; i < width; i += 2) {
            g += mass[i];
            e += mass[i + 1];
        }
        auto k = layer.select(q, offset, g + e, [=](const Matrix& op) {
            return g * (std::norm(op[0]) + std::norm(op[2])) +
                   e * (std::norm(op[1]) + std::norm(op[3]));
        });
        offset += layer.counts[q];
        bool flip = !diagonal(k);
        C a = k[flip ? 2 : 0], b = k[flip ? 1 : 3];
        // An overall positive scalar cancels, even for rare outcomes.
        const double scale = std::max(std::abs(a), std::abs(b));
        if (!(scale > 0))
            return KF_STATE;
        a /= scale;
        b /= scale;
        product.append(q, a, b, flip);
        double u = std::norm(a), v = std::norm(b);
        for (size_t i = 0; i < width / 2; ++i)
            mass[i] = u * mass[2 * i] + v * mass[2 * i + 1];
    }
    // Subnormal weights cannot reliably normalize a complex state.
    if (!std::isnormal(mass[0]))
        return KF_STATE;
    product.apply(state, size, 1 / std::sqrt(mass[0]));
    return KF_OK;
}

// General local matrices can interfere. Work on a private copy so a
// numerical failure cannot leak a partially applied layer to the caller.
int sequential(Layer& layer, double* state, size_t size) {
    std::vector<C> x(size);
    double total = 0;
    for (size_t i = 0; i < size; ++i)
        total += std::norm(x[i] = load(state, i));
    if (!(std::abs(total - 1) <= 1e-9))
        return KF_STATE;
    size_t offset = 0;
    for (size_t q = 0; q < layer.n; ++q) {
        const size_t s = size_t{1} << q;
        auto weight = [&](const Matrix& op) {
            double p = 0;
            for (size_t j = 0; j < size; j += 2 * s)
                for (size_t i = j; i < j + s; ++i) {
                    const C a = x[i], b = x[i + s];
                    p += std::norm(op[0] * a + op[1] * b) + std::norm(op[2] * a + op[3] * b);
                }
            return p;
        };
        auto k = layer.select(q, offset, total, weight);
        offset += layer.counts[q];
        double norm = 0;
        for (size_t j = 0; j < size; j += 2 * s)
            for (size_t i = j; i < j + s; ++i) {
                const C a = x[i], b = x[i + s];
                x[i] = k[0] * a + k[1] * b;
                x[i + s] = k[2] * a + k[3] * b;
                norm += std::norm(x[i]) + std::norm(x[i + s]);
            }
        if (!std::isnormal(norm))
            return KF_STATE;
        const double scale = 1 / std::sqrt(norm);
        for (auto& z : x)
            z *= scale;
        total = 1;
    }
    for (size_t i = 0; i < size; ++i)
        store(state, i, x[i]);
    return KF_OK;
}
} // namespace

extern "C" int kf_apply(double* state, size_t size, const double* ops, size_t count,
                        const uint32_t* counts, const double* draws, size_t n, uint32_t* outcomes,
                        int* fused) try {
    if (!state || !ops || !counts || !draws || !outcomes || !fused || !n || n > KF_MAX_SITES ||
        size != (size_t{1} << n) || count > SIZE_MAX / 8)
        return KF_SHAPE;
    Layer layer{ops, counts, draws, n};
    int status = layer.validate(count);
    if (status != KF_OK)
        return status;
    status = layer.fused ? contract(layer, state, size) : sequential(layer, state, size);
    if (status == KF_OK) {
        std::copy_n(layer.labels.data(), n, outcomes);
        *fused = layer.fused;
    }
    return status;
} catch (const std::bad_alloc&) {
    return KF_ALLOC;
} catch (...) {
    return KF_INTERNAL;
}
