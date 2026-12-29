using KrausFlow
state = ComplexF64[1, 0, 0, 1] / sqrt(2)
mask = damp!(state, 0.4, [0.1]; reference=1)
@assert mask == 1 && state ≈ ComplexF64[0, 0, 1, 0]
println("jump mask ", mask, ", amplitude at |10> ", state[3])
