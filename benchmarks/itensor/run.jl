# Run from the repository root. The experiment uses the installed C ABI
# through the unmodified Julia binding, with no full-register dense conversion.
include("../../examples/itensor.jl")
using .ITensorKrausFlow, ITensors, ITensorMPS, KrausFlow
using LinearAlgebra, Random, Statistics, JSON3, Dates

const METHODS = (:gates, :julia, :krausflow)
const N = 48
const REPEATS = 21
const WARMUPS = 3
const SEED = 27128
const DEFER_GC = "--defer-gc" in ARGS

# Independent reference. Prebuild both local operators before the clock starts.
function gates(s, p)
    return [(ITensor(ComplexF64[0 sqrt(loss); 0 0], prime(i), dag(i)),
             ITensor(ComplexF64[1 0; 0 sqrt(1-loss)], prime(i), dag(i)))
            for (i, loss) in zip(s, p)]
end

function gate_sweep!(m, s, ops, u, width, move!)
    flags = falses(length(s))
    ITensorKrausFlow.sweep!(m, s, width, move!) do A, _, r
        for q in r
            jump, stay = ops[q]
            candidate = noprime(jump * A)
            w = norm(candidate)
            flags[q] = u[q] < w^2
            A = flags[q] ? candidate / w : normalize(noprime(stay * A))
        end
        return A
    end
    return flags
end

# Same buffer boundary as C++. A direct Julia loop needs no scratch storage.
# Inputs are normalized. Compute the excited mass, then update in place.
function direct!(v, p, u)
    mask = UInt32(0)
    @inbounds for q in eachindex(p)
        iszero(p[q]) && continue
        d = 1 << (q - 1)
        e = 0.0
        for i in 1:2d:length(v)
            @simd for j in i:i+d-1
                e += abs2(v[j+d])
            end
        end
        if u[q] < p[q] * e
            mask |= UInt32(d)
            a = inv(sqrt(e))
            for i in 1:2d:length(v)
                @simd for j in i:i+d-1
                    v[j] = a * v[j+d]
                    v[j+d] = 0
                end
            end
        else
            a = inv(sqrt(1 - p[q] * e))
            b = a * sqrt(1 - p[q])
            for i in 1:2d:length(v)
                @simd for j in i:i+d-1
                    v[j] *= a
                    v[j+d] *= b
                end
            end
        end
    end
    return mask
end

# Record the inner call separately. Both packed implementations pay for the
# same clock reads. Center moves, conversions and allocations stay in total_ns.
mutable struct Profiled{F}
    update!::F
    ns::UInt64
end
function (timer::Profiled)(args...)
    t = time_ns()
    result = timer.update!(args...)
    timer.ns += time_ns() - t
    return result
end

function timed_sweep(method, m, s, ops, p, u, width)
    move! = Profiled(orthogonalize!, UInt64(0))
    if method == :gates
        result = @timed gate_sweep!(m, s, ops, u, width, move!)
        kernel = nothing
    else
        timer = Profiled(method == :julia ? direct! : damp_sites!, UInt64(0))
        result = @timed ITensorKrausFlow.packed_sweep!(timer, move!, m, s, p, u, width)
        kernel = timer.ns
    end
    row = (; total_ns=round(Int, 1e9 * result.time), kernel_ns=kernel, move_ns=move!.ns,
             julia_bytes=result.bytes, gc_ns=round(Int, 1e9 * result.gctime))
    return result.value, row
end

function run_case(chi, width)
    rng = Xoshiro(SEED + chi)
    sites = siteinds("Qubit", N)
    single = random_mps(rng, ComplexF64, sites; linkdims=chi)
    orthogonalize!(single, 1)
    normalize!(single)
    initial = width == 1 ? single : group_sites(single, width)
    p = collect(range(0.04, 0.24; length=N))
    ops = gates(sites, p)
    draws = rand(Xoshiro(SEED), N, WARMUPS + REPEATS)
    samples = []
    for trial in axes(draws, 2)
        u = draws[:, trial]
        records, flags, states = Dict(), Dict(), Dict()
        order = circshift(collect(METHODS), trial % 3)
        for method in order
            m = deepcopy(initial)
            # Optional sensitivity check. Restore the collector between sweeps,
            # including on exceptions. The default run includes GC throughout.
            was_enabled = DEFER_GC && GC.enable(false)
            try
                flags[method], records[method] = timed_sweep(method, m, sites, ops, p, u, width)
            finally
                DEFER_GC && GC.enable(was_enabled)
            end
            DEFER_GC && @assert records[method].gc_ns == 0
            states[method] = m
        end
        @assert flags[:gates] == flags[:julia] == flags[:krausflow]
        # Overlap is invariant to gauges on internal bonds. Keep the complex
        # phase as well. The full-state norm check uses an independent contraction.
        deviation = maximum(abs(1 - inner(states[:gates], states[k])) for k in METHODS)
        norm_error = maximum(abs(1 - inner(m, m)) for m in values(states))
        @assert max(deviation, norm_error) < 1e-10
        trial <= WARMUPS && continue
        push!(samples, (; order, jumps=findall(flags[:gates]), overlap_error=deviation,
                        norm2_error=norm_error, records))
    end
    times(k) = [t.records[k].total_ns for t in samples]
    println("chi=$chi width=$width  medians (ms) ",
            round.([median(times(k)) / 1e6 for k in METHODS]; digits=3),
            "  packed Julia / C++ ", round(median(times(:julia) ./ times(:krausflow)); digits=3))
    flush(stdout)
    return (; chi, width, max_center=maximum(A -> prod(dim, inds(A)), initial), samples)
end

function main()
    BLAS.set_num_threads(1)
    @assert Threads.nthreads() == 1
    rows = [run_case(chi, 1) for chi in (4, 8, 16, 32, 64, 128)]
    append!(rows, [run_case(16, width) for width in (2, 3, 4, 6, 8)])
    # Grouping within the same random state also preserves the physical record.
    @assert all([s.jumps for s in r.samples] == [s.jumps for s in rows[3].samples]
                for r in rows if r.chi == 16)
    metadata = (; date=string(today()), system=Sys.MACHINE, cpu=Sys.CPU_NAME,
                julia=string(VERSION), ITensors=string(pkgversion(ITensors)),
                ITensorMPS=string(pkgversion(ITensorMPS)), KrausFlow=string(pkgversion(KrausFlow)),
                julia_threads=Threads.nthreads(), blas_threads=BLAS.get_num_threads(),
                qubits=N, repeats=REPEATS, warmups=WARMUPS, seed=SEED,
                losses="linear 0.04 to 0.24 inclusive", methods=METHODS)
    filename = DEFER_GC ? "itensor-gc-control.json" : "itensor.json"
    path = joinpath(@__DIR__, "..", "results", filename)
    open(path, "w") do io
        JSON3.pretty(io, (; metadata, rows))
        println(io)
    end
end

main()
