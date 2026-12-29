include("../../examples/itensor.jl")
using .ITensorKrausFlow, ITensors, ITensorMPS, KrausFlow, LinearAlgebra, Random, Test

dense(psi, sites) = vec(Array(prod(psi), sites...))

@testset "Conditioning on a Bell pair" begin
    s = siteinds("Qubit", 2)
    bell = ComplexF64[1, 0, 0, 1] / sqrt(2)
    psi = MPS(ITensor(reshape(bell, 2, 2), s...), s)
    orthogonalize!(psi, 1)
    # For the same second draw, jumping at site 1 changes the second decision.
    for width in (1, 2), (u, expected) in [(0.1, [true, true]), (0.3, [false, false])]
        m = group_sites(psi, width)
        @test damp_sweep!(m, s, [0.4, 0.5], [u, 0.25]; width) == expected
        @test norm(m) ≈ 1
    end
end

@testset "Exact MPS replay with uneven links and grouped sites" begin
    rng = Xoshiro(572)
    s = siteinds("Qubit", 8)
    eye = ComplexF64[1 0; 0 1]
    x = ComplexF64[0 1; 1 0]
    z = ComplexF64[1 0; 0 -1]
    pauli = [sqrt(0.7)*eye, sqrt(0.2)*x, sqrt(0.1)*z]
    weak = [(sqrt(0.8)*eye + t*sqrt(0.2)*x) / sqrt(2) for t in (1, -1)]
    for chi in (1, 5, 8)
        psi = random_mps(rng, ComplexF64, s; linkdims=chi)
        orthogonalize!(psi, 1)
        normalize!(psi)
        initial = dense(psi, s)
        for width in (1, 2, 4)
            grouped = group_sites(psi, width)
            @test dense(grouped, s) ≈ initial
            for p in (zeros(8), ones(8), collect(range(0.0, 0.5; length=8)))
                u = rand(rng, 8)
                v, m = copy(initial), deepcopy(grouped)
                mask = damp_sites!(v, p, u)
                flags = damp_sweep!(m, s, p, u; width)
                @test flags == [isodd(mask >> q) for q in 0:7]
                @test norm(dense(m, s) - v) < 1e-12
                @test orthocenter(m) == length(m)
            end
            for base in (pauli, weak)
                sets = [isodd(j) ? base : [eye] for j in 1:8]
                u = rand(rng, 8)
                v, m = copy(initial), deepcopy(grouped)
                labels, _ = apply!(KrausLayer(sets), v, u)
                @test kraus_sweep!(m, s, sets, u; width) == labels
                @test norm(dense(m, s) - v) < 1e-12
            end
            @test dense(grouped, s) ≈ initial
        end
        @test_throws ArgumentError group_sites(psi, 3)
        @test_throws ArgumentError damp_sweep!(copy(psi), reverse(s), zeros(8), zeros(8))
        @test_throws DimensionMismatch damp_sweep!(copy(psi), s, zeros(8), zeros(7))
    end
    @test_throws ArgumentError ITensorKrausFlow.pack(ITensor(Index(2^18+1)), Index[])
end

@testset "Capacity and repeated sweeps" begin
    rng = Xoshiro(912)
    sites = siteinds("Qubit", 32)
    psi = random_mps(rng, ComplexF64, sites; linkdims=8)
    orthogonalize!(psi, 1)
    normalize!(psi)
    @test_throws ArgumentError group_sites(psi, 16)
    @test_throws ArgumentError group_sites(psi, 32)
    p = collect(range(0.02, 0.17; length=length(sites)))
    single, paired = deepcopy(psi), group_sites(psi, 2)
    for _ in 1:3
        u = rand(rng, length(sites))
        @test damp_sweep!(single, sites, p, u) == damp_sweep!(paired, sites, p, u; width=2)
        ref = group_sites(orthogonalize(single, 1), 2)
        @test abs(1 - inner(ref, paired)) < 1e-12
    end
end
