#pragma once

#include <cstdlib>
#include <iomanip>
#include <iostream>

// CTest captures stderr. Keep checks active in Release builds and print enough
// precision to diagnose rounding differences without rerunning under a debugger.
template <class... Args> int fail(const Args&... details) {
    std::cerr << std::setprecision(17) << "FAIL: ";
    (std::cerr << ... << details) << '\n';
    return EXIT_FAILURE;
}
