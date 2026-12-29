#include <krausflow/damping.h>

#include <array>
#include <cmath>
#include <memory>
#include <new>

extern "C" int kf_abi_version() {
    return KF_ABI_VERSION;
}

extern "C" const char* kf_message(int status) {
    switch (status) {
    case KF_OK:
        return "success";
    case KF_SHAPE:
        return "expected 1 to 18 sites, a valid reference and one draw per active site";
    case KF_LOSS:
        return "loss must be finite and in [0, 1]";
    case KF_DRAW:
        return "draws must be finite and in [0, 1)";
    case KF_STATE:
        return "expected a finite normalized state and a normal, positive branch weight";
    case KF_CHANNEL:
        return "expected nonempty finite Kraus sets with sum K* K equal to identity";
    case KF_ALLOC:
        return "unable to allocate trajectory workspace";
    default:
        return "internal trajectory error";
    }
}

extern "C" int kf_damp(double* state, size_t size, double loss, const double* draws, size_t count,
                       int reference, uint32_t* jump_mask) {
    if (!state || !jump_mask || (count && !draws) || reference < KF_NO_REFERENCE ||
        count > KF_MAX_SITES)
        return KF_SHAPE;
    const size_t sites = count + (reference != KF_NO_REFERENCE);
    if (!sites || sites > KF_MAX_SITES || size != (size_t{1} << sites) ||
        reference >= static_cast<int>(sites))
        return KF_SHAPE;
    if (!(loss >= 0 && loss <= 1))
        return KF_LOSS;
    // Expand the original compact draw layout into physical bit order.
    std::array<double, KF_MAX_SITES> losses, uniforms;
    for (size_t q = 0, k = 0; q < sites; ++q) {
        const bool skip = static_cast<int>(q) == reference;
        losses[q] = skip ? 0 : loss;
        uniforms[q] = skip ? 0 : draws[k++];
    }
    return kf_damp_sites(state, size, losses.data(), uniforms.data(), sites, jump_mask);
}

extern "C" int kf_damp_sites(double* state, size_t size, const double* losses, const double* draws,
                             size_t sites, uint32_t* jump_mask) try {
    if (!state || !jump_mask || !losses || !draws || !sites || sites > KF_MAX_SITES ||
        size != (size_t{1} << sites))
        return KF_SHAPE;
    bool active = false;
    for (size_t q = 0; q < sites; ++q) {
        if (!(losses[q] >= 0 && losses[q] <= 1))
            return KF_LOSS;
        if (!(draws[q] >= 0 && draws[q] < 1))
            return KF_DRAW;
        active |= losses[q] > 0;
    }

    // A normalized input is part of the API, including for a zero-loss call.
    std::unique_ptr<double[]> mass(new double[size]);
    double norm = 0;
    for (size_t i = 0; i < size; ++i) {
        const double re = state[2 * i], im = state[2 * i + 1];
        mass[i] = re * re + im * im;
        norm += mass[i];
    }
    if (!(std::abs(norm - 1) <= 1e-9))
        return KF_STATE;
    if (!active) {
        *jump_mask = 0;
        return KF_OK;
    }

    // Each contraction sums over one more low bit, conditioned on previous
    // Kraus outcomes. Only the surviving populations enter the next draw.
    uint32_t jumps = 0;
    size_t n = size;
    for (int q = 0; n > 1; ++q, n /= 2) {
        const double loss = losses[q];
        if (loss == 0) {
            for (size_t i = 0; i < n / 2; ++i)
                mass[i] = mass[2 * i] + mass[2 * i + 1];
            continue;
        }
        double ground = 0, excited = 0;
        for (size_t i = 0; i < n; i += 2) {
            ground += mass[i];
            excited += mass[i + 1];
        }
        const double total = ground + excited;
        if (!(total > 0))
            return KF_STATE;
        if (draws[q] < loss * (excited / total)) {
            jumps |= 1u << q;
            // Common loss factors cancel when normalizing this branch.
            for (size_t i = 0; i < n / 2; ++i)
                mass[i] = mass[2 * i + 1];
        } else {
            for (size_t i = 0; i < n / 2; ++i)
                mass[i] = mass[2 * i] + (1 - loss) * mass[2 * i + 1];
        }
    }
    // Squared amplitudes in the subnormal range can lose most significant bits.
    // Reject before committing an inaccurate normalization to caller memory.
    if (!std::isnormal(mass[0]))
        return KF_STATE;

    // Reuse the contracted workspace for products of no-jump factors. Each
    // new bit doubles the table, requiring only size - 1 multiplications.
    mass[0] = 1 / std::sqrt(mass[0]);
    for (size_t q = 0; q < sites; ++q) {
        const size_t stride = size_t{1} << q;
        const double factor = (jumps & stride) ? 1 : std::sqrt(1 - losses[q]);
        for (size_t i = 0; i < stride; ++i)
            mass[i + stride] = mass[i] * factor;
    }

    // Each surviving source maps to a unique index at or below it, so the
    // forward pass can safely write in place without a second state vector.
    for (uint32_t i = 0; i < size; ++i) {
        if ((i & jumps) == jumps) {
            const double factor = mass[i];
            const auto dst = 2 * (i ^ jumps);
            state[dst] = state[2 * i] * factor;
            state[dst + 1] = state[2 * i + 1] * factor;
        }
        if (jumps)
            state[2 * i] = state[2 * i + 1] = 0;
    }
    *jump_mask = jumps;
    return KF_OK;
} catch (const std::bad_alloc&) {
    return KF_ALLOC;
} catch (...) {
    return KF_INTERNAL;
}
