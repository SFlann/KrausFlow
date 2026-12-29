#pragma once
#include "damping.hpp"

#include <array>
#include <limits>

namespace krausflow {
using Matrix = std::array<std::complex<double>, 4>; // row-major
using Channel = std::vector<Matrix>;

struct Trajectory {
    std::vector<std::uint32_t> outcomes;
    bool fused;
};

// Pack once for repeated calls. No simulator or RNG ownership.
class KrausLayer {
    std::vector<std::complex<double>> operators_;
    std::vector<std::uint32_t> counts_;

  public:
    explicit KrausLayer(const std::vector<Channel>& channels) {
        if (channels.empty() || channels.size() > KF_MAX_SITES)
            throw std::invalid_argument("expected 1 to 18 sites");
        for (const auto& set : channels) {
            if (set.empty() || set.size() > std::numeric_limits<std::uint32_t>::max())
                throw std::invalid_argument("invalid operator count");
            counts_.push_back(static_cast<std::uint32_t>(set.size()));
            for (const auto& op : set)
                operators_.insert(operators_.end(), op.begin(), op.end());
        }
    }

    Trajectory apply(std::vector<std::complex<double>>& state,
                     const std::vector<double>& draws) const {
        if (draws.size() != counts_.size())
            throw std::invalid_argument("one draw per site");
        Trajectory result{std::vector<std::uint32_t>(draws.size()), false};
        int fused = 0;
        detail::check(kf_apply(reinterpret_cast<double*>(state.data()), state.size(),
                               reinterpret_cast<const double*>(operators_.data()),
                               operators_.size() / 4, counts_.data(), draws.data(), counts_.size(),
                               result.outcomes.data(), &fused));
        result.fused = fused != 0;
        return result;
    }
};
} // namespace krausflow
