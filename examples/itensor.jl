# Optional adapter for dense, CPU, qubit MPS. Run from the repository root with
# julia --project=benchmarks/itensor examples/itensor.jl

module ITensorKrausFlow

using ITensors, ITensorMPS, KrausFlow
export damp_sweep!, kraus_sweep!, group_sites

"""Combine adjacent sites of a left-centered MPS, preserving the right isometries."""
function group_sites(psi::MPS, width::Int)
    1 <= width <= 18 && length(psi) % width == 0 ||
        throw(ArgumentError("width must be in 1:18 and divide length"))
    orthocenter(psi) == 1 || throw(ArgumentError("move the center to site 1 before grouping"))
    tensors = ITensor[]
    for i in 1:width:length(psi)
        left = i == 1 ? 1 : linkdim(psi, i - 1)
        right = i + width > length(psi) ? 1 : linkdim(psi, i + width - 1)
        (1 << width) * left * right <= 2^18 ||
            throw(ArgumentError("group exceeds the 2^18 amplitude limit"))
        push!(tensors, prod(psi[j] for j in i:i+width-1))
    end
    return MPS(tensors; ortho_lims=1:1)
end

# All three benchmark paths use the same center moves and physical site order.
function sweep!(update, psi, sites, width, move! = orthogonalize!)
    1 <= width <= 18 && length(psi) * width == length(sites) ||
        throw(ArgumentError("expected width physical qubits per tensor"))
    all(i -> dim(i) == 2 && !hasqns(i), sites) ||
        throw(ArgumentError("expected dense qubit indices"))
    for j in eachindex(psi)
        r = ((j - 1) * width + 1):(j * width)
        physical = sites[r]
        issetequal(siteinds(psi, j), physical) ||
            throw(ArgumentError("incorrect physical indices at tensor $j"))
        move!(psi, j)
        psi[j] = update(psi[j], physical, r)
    end
    return psi
end

# Julia's first array index varies fastest. All physical bits come before the
# two link indices. The unused tail of the final spectator space stays zero.
function pack(A, physical)
    order = (physical..., filter(i -> i ∉ physical, inds(A))...)
    n = prod(dim, order)
    n <= 2^18 || throw(ArgumentError("center exceeds the 2^18 amplitude limit"))
    v = vec(Array{ComplexF64}(A, order...))
    if !ispow2(n)
        v = copyto!(zeros(ComplexF64, nextpow(2, n)), v)
    end
    return v, order
end

function unpack(v, order)
    n = prod(dim, order)
    raw = n == length(v) ? v : v[1:n]
    return itensor(reshape(raw, dim.(order)), order...)
end

function padded(values, r, nbits)
    out = zeros(nbits)
    copyto!(out, 1, values, first(r), length(r))
    return out
end

"""Sample in place, returning one jump flag per physical qubit in site order."""
function damp_sweep!(psi, sites, losses, draws; width=1)
    return packed_sweep!(damp_sites!, orthogonalize!, psi, sites, losses, draws, width)
end

# The profiler can substitute a Julia control and time both operations.
function packed_sweep!(kernel!, move!, psi, sites, losses, draws, width)
    length(losses) == length(draws) == length(sites) || throw(DimensionMismatch())
    jumps = falses(length(sites))
    sweep!(psi, sites, width, move!) do A, physical, r
        v, order = pack(A, physical)
        bits = trailing_zeros(length(v))
        mask = kernel!(v, padded(losses, r, bits), padded(draws, r, bits))
        for (k, i) in enumerate(r)
            jumps[i] = !iszero(mask & (1 << (k - 1)))
        end
        return unpack(v, order)
    end
    return jumps
end

"""Sample arbitrary local Kraus sets, returning zero-based physical outcomes."""
function kraus_sweep!(psi, sites, channels, draws; width=1)
    length(channels) == length(draws) == length(sites) || throw(DimensionMismatch())
    labels = Vector{UInt32}(undef, length(sites))
    spectator = [ComplexF64[1 0; 0 1]]
    sweep!(psi, sites, width) do A, physical, r
        v, order = pack(A, physical)
        bits = trailing_zeros(length(v))
        layer = KrausLayer(vcat(channels[r], fill(spectator, bits - width)))
        result, _ = apply!(layer, v, padded(draws, r, bits))
        copyto!(labels, first(r), result, 1, width)
        return unpack(v, order)
    end
    return labels
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    using .ITensorKrausFlow, ITensors, ITensorMPS, LinearAlgebra, Random
    rng = Xoshiro(73)
    s = siteinds("Qubit", 48)
    psi = random_mps(rng, ComplexF64, s; linkdims=16)
    orthogonalize!(psi, 1)
    normalize!(psi)
    jumps = damp_sweep!(psi, s, fill(0.1, length(s)), rand(rng, length(s)))
    @assert norm(psi) ≈ 1
    println("Jumped sites (Julia indices) ", findall(jumps))
end
