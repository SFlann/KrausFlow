using KrausFlow, Test

@testset "Conditional damping" begin
    bell = ComplexF64[1, 0, 0, im] / sqrt(2)
    state = copy(bell)
    @test damp!(state, 0.4, [0.1]; reference=1) == 1
    @test state ≈ ComplexF64[0, 0, im, 0]
    state = copy(bell)
    @test damp!(state, 0.4, [0.3]; reference=1) == 0
    @test state ≈ ComplexF64[1, 0, 0, im * sqrt(0.6)] / sqrt(1.6)
    state = copy(bell)
    @test damp!(state, 0.4, [0.1, 0.3]) == 3
    @test state ≈ ComplexF64[im, 0, 0, 0]
    state = ComplexF64[0, 1]
    @test damp!(state, 1.0, Float64[]; reference=0) == 0
    @test state == [0, 1]
    @test damp!(state, 1.0, [0.0]) == 1
    @test state == [1, 0]
    @test_throws ArgumentError damp!(state, 1.1, [0.1])
    @test_throws ArgumentError damp!(state, 0.1, [NaN])
    @test_throws ArgumentError damp!(state, 0.1, [0.5]; reference=-1)
    @test_throws ArgumentError damp!(state, 0.1, Float64[])
    @test_throws DomainError damp!(zeros(ComplexF64, 2), 0.1, [0.2])
    @test state == [1, 0]
end

@testset "Site-specific losses" begin
    state = ComplexF64[0, 0, 0, 0, 0, 0, 0, im]
    @test damp_sites!(state, [0., 1., 0.], [0., 0., 0.]) == 2
    @test state == ComplexF64[0, 0, 0, 0, 0, im, 0, 0]
    saved = copy(state)
    @test_throws ArgumentError damp_sites!(state, zeros(3), zeros(2))
    @test_throws ArgumentError damp_sites!(state, [1., 0., NaN], zeros(3))
    @test_throws ArgumentError damp_sites!(state, zeros(3), ones(3))
    @test state == saved
end

@testset "Local Kraus layers" begin
    reset = [[1 0; 0 0], [0 1; 0 0]]
    y = [0 -im; im 0]
    x = ComplexF64[0, 1, 0, 0]
    labels, path = apply!(KrausLayer([reset,[y]]), x, [0.8,0.1])
    @test labels == [1,0]
    @test path == :fused
    @test x ≈ [0,0,im,0]
    h = [1 1; 1 -1] / sqrt(2)
    state = ComplexF64[1,-1] / sqrt(2)
    labels, path = apply!(KrausLayer([[k*h for k in reset]]), state, [0.2])
    @test labels == [1]
    @test path == :sequential
    @test state ≈ [1,0]
    @test_throws ArgumentError apply!(KrausLayer([[2*h]]),state,[0.3])
    @test_throws ArgumentError apply!(KrausLayer([reset]),state,Float64[])
    @test_throws ArgumentError KrausLayer([[zeros(2,3)]])
end

@testset "Numerical failure preserves caller state" begin
    original = ComplexF64[1, 2e-162im]
    state = copy(original)
    @test_throws DomainError damp_sites!(state, [1.0], [0.0])
    @test isequal(state, original)
    for jump in ([0 1; 0 0], [0 0.8; 0 0.6])
        layer = KrausLayer([[jump, [1 0; 0 0]]])
        @test_throws DomainError apply!(layer, state, [0.0])
        @test isequal(state, original)
    end
end
