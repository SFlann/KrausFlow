using KrausFlow

reset = [[1 0; 0 0], [0 1; 0 0]]
phase = [sqrt(0.8) * [1 0; 0 1], sqrt(0.2) * [1 0; 0 -1]]
layer = KrausLayer([reset, phase])
psi = ComplexF64[1, 0, 0, im] / sqrt(2)
labels, path = apply!(layer, psi, [0.7, 0.9])
@assert labels == [1, 1] && path == :fused
@assert psi ≈ [0, 0, -im, 0]
println("Outcomes ", labels, ", path ", path)
