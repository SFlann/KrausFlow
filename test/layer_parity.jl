using KrausFlow, Test
@testset "Layer labels, paths and complex amplitudes" begin
    open(only(ARGS), "r") do io
        while !eof(io)
            n = read(io, Int32)
            fused = read(io, Int32) == 1
            counts = read!(io, Vector{Int32}(undef, n))
            ops = [[permutedims(read!(io, Matrix{ComplexF64}(undef,2,2)))
                    for _ in 1:r] for r in counts]
            draws = read!(io, Vector{Float64}(undef,n))
            state = read!(io, Vector{ComplexF64}(undef,1 << n))
            expected = read!(io, Vector{UInt32}(undef,n))
            target = read!(io, similar(state))
            labels, path = apply!(KrausLayer(ops),state,draws)
            @test labels == expected
            @test path == (fused ? :fused : :sequential)
            @test isapprox(state,target;rtol=2e-13,atol=2e-13)
        end
    end
end
