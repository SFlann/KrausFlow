#include <krausflow/damping.h>
#include <stdio.h>
int main(void) {
    double psi[] = {0, 0, 0, 1};
    const double reset[] = {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0};
    const uint32_t count = 2;
    const double u = .25;
    uint32_t outcome;
    int fused;
    if (kf_abi_version() != KF_ABI_VERSION)
        return 1;
    int status = kf_apply(psi, 2, reset, 2, &count, &u, 1, &outcome, &fused);
    if (status != KF_OK) {
        fprintf(stderr, "%s\n", kf_message(status));
        return 2;
    }
    return fused && outcome == 1 && psi[1] == 1 && psi[3] == 0 ? 0 : 3;
}
