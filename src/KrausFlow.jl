module KrausFlow

using Libdl
export damp!, damp_sites!, KrausLayer, apply!

const handle = Ref{Ptr{Cvoid}}(C_NULL)
const sites_fn = Ref{Ptr{Cvoid}}(C_NULL)
const apply_fn = Ref{Ptr{Cvoid}}(C_NULL)
const fn = Ref{Ptr{Cvoid}}(C_NULL)
const message = Ref{Ptr{Cvoid}}(C_NULL)

function __init__()
    lib = Sys.iswindows() ? joinpath("bin", "krausflow.dll") :
          joinpath("lib", "libkrausflow." * Libdl.dlext)
    path = get(ENV, "KRAUSFLOW_LIBRARY", joinpath(@__DIR__, "..", "deps", "usr", lib))
    isfile(path) || error("Missing $path. Run julia --project=. deps/build.jl or set KRAUSFLOW_LIBRARY.")
    handle[] = Libdl.dlopen(path)
    version = ccall(Libdl.dlsym(handle[], :kf_abi_version), Cint, ())
    version == 1 || error("KrausFlow requires ABI 1, found $version")
    apply_fn[] = Libdl.dlsym(handle[], :kf_apply)
    fn[] = Libdl.dlsym(handle[], :kf_damp)
    sites_fn[] = Libdl.dlsym(handle[], :kf_damp_sites; throw_error=false)
    sites_fn[] != C_NULL || error("Missing kf_damp_sites. Rebuild with julia --project=. deps/build.jl.")
    message[] = Libdl.dlsym(handle[], :kf_message)
end

"""
    damp!(state::Vector{ComplexF64}, loss, draws::Vector{Float64}; reference=nothing)

Apply one interval in place, returning a UInt32 jump mask. Bit labels are
zero-based, including the optional reference. The first draw is for the
lowest active bit. Use a normalized state and one draw per active bit.
"""
function damp!(state::Vector{ComplexF64}, loss::Real, draws::Vector{Float64};
               reference::Union{Integer,Nothing}=nothing)
    if reference !== nothing && (reference isa Bool || !(0 <= reference < 18))
        throw(ArgumentError("reference must be a zero-based bit index or nothing"))
    end
    Base.mightalias(state, draws) && throw(ArgumentError("state and draws must not overlap"))
    bit = isnothing(reference) ? -1 : reference
    jumps = Ref{UInt32}(0)
    status = ccall(fn[], Cint, (Ptr{ComplexF64}, Csize_t, Cdouble, Ptr{Float64},
                               Csize_t, Cint, Ref{UInt32}),
                   state, length(state), loss, draws, length(draws), bit, jumps)
    return checked_result(status, jumps[], loss)
end

"""
    damp_sites!(state::Vector{ComplexF64}, losses::Vector{Float64}, draws::Vector{Float64})

Sample an interval in place, returning a UInt32 jump mask. Index q+1 holds
the loss and uniform for bit q. A zero loss protects a bit and keeps its slot.
"""
function damp_sites!(state::Vector{ComplexF64}, losses::Vector{Float64}, draws::Vector{Float64})
    length(losses) == length(draws) || throw(ArgumentError("expected one draw per loss"))
    (Base.mightalias(state, draws) || Base.mightalias(state, losses)) &&
        throw(ArgumentError("state must not overlap losses or draws"))
    jumps = Ref{UInt32}(0)
    status = ccall(sites_fn[], Cint, (Ptr{ComplexF64}, Csize_t, Ptr{Float64}, Ptr{Float64},
                                     Csize_t, Ref{UInt32}),
                   state, length(state), losses, draws, length(draws), jumps)
    return checked_result(status, jumps[], losses)
end

function checked_result(status, mask, loss)
    if status != 0
        msg = unsafe_string(ccall(message[], Cstring, (Cint,), status))
        status == 5 && throw(OutOfMemoryError())
        status == 4 && throw(DomainError(loss, msg))
        status == 6 && error(msg)
        throw(ArgumentError(msg))
    end
    return mask
end

"""One sequence of 2×2 Kraus matrices per bit. First set acts on bit 0."""
struct KrausLayer
    ops::Vector{ComplexF64}
    counts::Vector{UInt32}
    function KrausLayer(channels)
        1 <= length(channels) <= 18 || throw(ArgumentError("expected 1 to 18 channels"))
        ops = ComplexF64[]
        counts = UInt32[]
        for channel in channels
            isempty(channel) && throw(ArgumentError("empty channel"))
            push!(counts, length(channel))
            for k in channel
                size(k) == (2, 2) || throw(ArgumentError("expected 2×2 operators"))
                append!(ops, (k[1,1], k[1,2], k[2,1], k[2,2]))
            end
        end
        new(ops, counts)
    end
end

"""Apply in place and return zero-based local outcomes and the execution path."""
function apply!(layer::KrausLayer, state::Vector{ComplexF64}, draws::Vector{Float64})
    n = length(layer.counts)
    n == length(draws) && length(layer.ops) % 4 == 0 ||
        throw(ArgumentError("invalid layer or draw count"))
    (Base.mightalias(state, draws) || Base.mightalias(state, layer.ops) ||
     Base.mightalias(state, layer.counts)) && throw(ArgumentError("overlapping state"))
    labels, fused = Vector{UInt32}(undef, n), Ref{Cint}(0)
    status = ccall(apply_fn[], Cint,
        (Ptr{ComplexF64}, Csize_t, Ptr{ComplexF64}, Csize_t, Ptr{UInt32},
         Ptr{Float64}, Csize_t, Ptr{UInt32}, Ref{Cint}),
        state, length(state), layer.ops, length(layer.ops) ÷ 4, layer.counts,
        draws, n, labels, fused)
    checked_result(status, labels, draws)
    return labels, fused[] == 1 ? :fused : :sequential
end

end
