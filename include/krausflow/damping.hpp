#pragma once
#include "damping.h"

#include <complex>
#include <cstddef>
#include <cstdint>
#include <new>
#include <stdexcept>
#include <vector>

namespace krausflow {

namespace detail {
inline void check(int status) {
    if (status == KF_OK)
        return;
    if (status == KF_ALLOC)
        throw std::bad_alloc();
    if (status == KF_STATE)
        throw std::domain_error(kf_message(status));
    if (status == KF_INTERNAL)
        throw std::runtime_error(kf_message(status));
    throw std::invalid_argument(kf_message(status));
}
} // namespace detail

// C++ guarantees array-oriented access to complex<double> via double*.
inline std::uint32_t damp(std::complex<double>* state, std::size_t amplitudes, double loss,
                          const double* draws, std::size_t draw_count,
                          int reference = KF_NO_REFERENCE) {
    std::uint32_t jumps;
    const int status = kf_damp(reinterpret_cast<double*>(state), amplitudes, loss, draws,
                               draw_count, reference, &jumps);
    detail::check(status);
    return jumps;
}

inline std::uint32_t damp_sites(std::complex<double>* state, std::size_t amplitudes,
                                const double* losses, const double* draws, std::size_t sites) {
    std::uint32_t jumps;
    const int status =
        kf_damp_sites(reinterpret_cast<double*>(state), amplitudes, losses, draws, sites, &jumps);
    detail::check(status);
    return jumps;
}

inline std::uint32_t damp_sites(std::vector<std::complex<double>>& state,
                                const std::vector<double>& losses,
                                const std::vector<double>& draws) {
    if (losses.size() != draws.size())
        throw std::invalid_argument("expected one draw per loss");
    return damp_sites(state.data(), state.size(), losses.data(), draws.data(), losses.size());
}
} // namespace krausflow
