# Recreate the inputs of benchmarks/itensor/run.jl. No MPS is expanded globally.
using ITensors, ITensorMPS, LinearAlgebra, Random
BLAS.set_num_threads(1)
const OUTPUT = joinpath(@__DIR__, "..", "..", "build", "mps-inputs")
mkpath(OUTPUT)
const N = 48
const SEED = 27128
const TRIALS = 24  # 3 warm-ups plus 21 trials
@assert Base.ENDIAN_BOM == 0x04030201
open(joinpath(OUTPUT, "noise.bin"), "w") do io
    write(io, collect(range(0.04, 0.24; length=N)))
    write(io, rand(Xoshiro(SEED), N, TRIALS))
end
for chi in (4, 8, 16, 32, 64, 128)
    sites = siteinds("Qubit", N)
    m = random_mps(Xoshiro(SEED + chi), ComplexF64, sites; linkdims=chi)
    orthogonalize!(m, 1)
    normalize!(m)
    open(joinpath(OUTPUT, "chi-$chi.bin"), "w") do io
        for j in 1:N
            left = j == 1 ? () : (linkind(m, j - 1),)
            right = j == N ? () : (linkind(m, j),)
            # Physical, right, left in Julia is left, right, physical in C order.
            write(io, Int32(isempty(left) ? 1 : dim(only(left))))
            write(io, Int32(isempty(right) ? 1 : dim(only(right))))
            write(io, Array(m[j], sites[j], right..., left...))
        end
    end
end
