# Build only the native library. No Julia registry or Python is needed.
root = dirname(@__DIR__)
build = joinpath(@__DIR__, "build")
prefix = joinpath(@__DIR__, "usr")
run(`cmake -S $root -B $build -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_INSTALL_PREFIX=$prefix`)
run(`cmake --build $build --config Release --target install`)
