using KrausFlow, Test

@testset "Python and Julia agree on masks and complex amplitudes" begin
    open(only(ARGS), "r") do io
        while !eof(io)
            n, bit = read(io, Int32), read(io, Int32)
            reference = bit == -1 ? nothing : bit
            loss = bit == -2 ? read!(io, Vector{Float64}(undef, n)) : read(io, Float64)
            state = read!(io, Vector{ComplexF64}(undef, 1 << n))
            draws = read!(io, Vector{Float64}(undef, n - (bit >= 0)))
            mask = read(io, UInt32)
            target = read!(io, similar(state))
            actual = bit == -2 ? damp_sites!(state, loss, draws) : damp!(state, loss, draws; reference)
            @test actual == mask
            @test isapprox(state, target; rtol=2e-13, atol=2e-13)
        end
    end
end
