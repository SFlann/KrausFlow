#ifndef KRAUSFLOW_H
#define KRAUSFLOW_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(KF_BUILD)
#define KF_API __declspec(dllexport)
#elif defined(_WIN32) && !defined(KF_EMBED)
#define KF_API __declspec(dllimport)
#elif defined(__GNUC__)
#define KF_API __attribute__((visibility("default")))
#else
#define KF_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum kf_status {
    KF_OK = 0,
    KF_SHAPE = 1,
    KF_LOSS = 2,
    KF_DRAW = 3,
    KF_STATE = 4,
    KF_ALLOC = 5,
    KF_INTERNAL = 6,
    KF_CHANNEL = 7
};
enum { KF_MAX_SITES = 18, KF_NO_REFERENCE = -1, KF_ABI_VERSION = 1 };

KF_API int kf_abi_version(void);
KF_API const char* kf_message(int status);

/* State contains 2 * amplitudes doubles in real,imaginary order. All buffers
 * must be valid and aligned. Writable buffers must not alias other buffers.
 * A reference of -1 damps every bit.
 * Draws are in ascending bit order, omitting the reference. On failure both
 * state and jump_mask are unchanged. No allocation crosses the ABI.
 * KF_STATE includes a zero or subnormal normalization weight. */
KF_API int kf_damp(double* state, size_t amplitudes, double loss, const double* draws,
                   size_t draw_count, int reference, uint32_t* jump_mask);

/* Same state, error and aliasing contract. Both arrays have exactly sites
 * entries in ascending bit order. A zero loss protects the corresponding
 * bit and still requires a valid draw in its slot. */
KF_API int kf_damp_sites(double* state, size_t amplitudes, const double* losses,
                         const double* draws, size_t sites, uint32_t* jump_mask);

/* Independent single-qubit Kraus sets in ascending bit order. Each operator
 * is four row-major complex entries (eight doubles). Counts, draws and
 * outcomes have length sites. Counts must sum to operator_count. Writable
 * buffers must be disjoint. Outcomes are zero-based within each site.
 * On success fused is one for diagonal/anti-diagonal operators, else zero.
 * Neither the state nor outputs are modified on a reported error. */
KF_API int kf_apply(double* state, size_t amplitudes, const double* operators,
                    size_t operator_count, const uint32_t* counts, const double* draws,
                    size_t sites, uint32_t* outcomes, int* fused);

#ifdef __cplusplus
}
#endif
#endif
