#!/usr/bin/env julia
#
# Cycling signature of subsegments of physical duration D of a periodic lift, in the comparison space Y_U(b) built from the period-1 lift and one period of the period-m lift (see cycling_rank_common_tube.jl for Y_U and for the radius convention).
#
# The trajectory is the periodic lift repeated several times (tiled_periodic_lift.py), with a physical time per sample. For every run a start time is drawn uniformly in one period. The segment starts at the first arc sample at or after the start time and, for every target duration, ends at the first arc sample whose physical time is at least the start time plus the duration. Segments of one run are nested. Bridge and corner samples carry the impact time, so they add no physical duration.
#
# Output: <prefix>_subsegments.csv (one row per run, duration and field, with all births) and <prefix>_subsegment_integer_bars.csv.

import Pkg
Pkg.activate(joinpath(@__DIR__, "..", "..", "period_doubling", "julia"); io=devnull)

using CyclingSignatures
using DelimitedFiles
using LinearAlgebra
using Printf
using Random

const CS = CyclingSignatures

function parse_cli(args)
    opts = Dict{String,String}(
        "gamma-dir" => "", "gamma-base" => "",
        "loop-dir" => "", "loop-base" => "",
        "tiled-dir" => "", "tiled-base" => "",
        "boxsize" => "", "sb-radius" => "1", "C" => "1.0",
        "fields" => "2,43", "durations" => "0.5:0.5:8.0",
        "n-runs" => "10", "seed" => "20261117", "period" => "",
        "out-dir" => "", "out-prefix" => "",
    )
    i = 1
    while i <= length(args)
        key = args[i][3:end]
        haskey(opts, key) || error("unknown argument --$key")
        opts[key] = args[i+1]
        i += 2
    end
    return opts
end

function load_lift(dir, base)
    X = Matrix(transpose(readdlm(joinpath(dir, base * "_positions.csv"), ' ', Float64)))
    T = Matrix(transpose(readdlm(joinpath(dir, base * "_tangents.csv"), ' ', Float64)))
    for col in eachcol(T)
        col ./= norm(col)
    end
    return [X; T]
end

vec_string(v) = join(Int.(collect(v)), ";")

function main(args)
    opts = parse_cli(args)
    b = parse(Float64, opts["boxsize"])
    sb_radius = parse(Int, opts["sb-radius"])
    C = parse(Float64, opts["C"])
    primes = parse.(Int, split(opts["fields"], ","))
    parts = parse.(Float64, split(opts["durations"], ":"))
    durations = collect(parts[1]:parts[2]:parts[3])
    n_runs = parse(Int, opts["n-runs"])
    seed = parse(Int, opts["seed"])
    period = parse(Float64, opts["period"])
    out_dir = opts["out-dir"]
    prefix = opts["out-prefix"]
    mkpath(out_dir)
    path_main = joinpath(out_dir, "$(prefix)_subsegments.csv")
    path_int = joinpath(out_dir, "$(prefix)_subsegment_integer_bars.csv")
    for p in (path_main, path_int)
        ispath(p) && error("refusing to overwrite $p")
    end

    gamma = load_lift(opts["gamma-dir"], opts["gamma-base"])
    loop = load_lift(opts["loop-dir"], opts["loop-base"])
    tiled = load_lift(opts["tiled-dir"], opts["tiled-base"])
    t_phys = vec(readdlm(joinpath(opts["tiled-dir"], opts["tiled-base"] * "_t_phys.csv"), Float64))
    kind = Int.(vec(readdlm(joinpath(opts["tiled-dir"], opts["tiled-base"] * "_kind.csv"), Float64)))
    n = size(tiled, 2)
    d = div(size(tiled, 1), 2)
    metric = DynamicDistance(d, C)
    h = maximum(metric(view(tiled, :, i), view(tiled, :, i + 1)) for i in 1:n-1)
    # The tiled samples are included in the cover so that every trajectory sample lies in a box of Y_U, whatever the sampling of the tiled lift.
    Y = sb_cubical_vr_comparison_space_via_cover(hcat(gamma, loop, tiled), b, sb_radius)
    beta1 = betti_1(Y)
    r_max = min(b, C / sb_radius)
    @printf("tiled trajectory: %d samples, h = %.6f; boxsize %g, beta1(Y_U) = %d, r_max = %g\n", n, h, b, beta1, r_max)
    flush(stdout)
    traj = RefinedEquidistantTrajectory(tiled, collect(1:n+1))
    space = TrajectorySpace(traj, Y, metric, r_max)
    arcs = findall(==(0), kind)

    rng = MersenneTwister(seed)
    io = open(path_main, "w")
    io_int = open(path_int, "w")
    println(io, "run,target_duration,start_index,end_index,t_start,realized_duration,n_samples,field,boxsize,beta1_Y,r_max,h,rank_at_r_max,births,cycling_vectors")
    println(io_int, "run,target_duration,birth,i,j,index_gap,annotation")
    for run in 1:n_runs
        u = rand(rng) * period
        i0 = arcs[findfirst(i -> t_phys[i] >= u, arcs)]
        for D in durations
            pos = findfirst(i -> i > i0 && t_phys[i] >= t_phys[i0] + D, arcs)
            pos === nothing && error("the tiled trajectory is too short for duration $D")
            i1 = arcs[pos]
            t1 = time()
            for p in primes
                sig = cycling_signature(space, i0:i1, r_max; field=FF{p})
                vectors = join([vec_string(col) for col in eachcol(sig.cycling_matrix)], "|")
                println(io, "$run,$D,$i0,$i1,$(t_phys[i0]),$(t_phys[i1] - t_phys[i0]),$(i1 - i0 + 1),F$p,$b,$beta1,$r_max,$h,$(length(sig.birth_vector)),\"$(join(sig.birth_vector, ";"))\",\"$vectors\"")
            end
            pts = tiled[:, i0:i1]
            bars = CS.trajectory_barcode(Val(:DistanceMatrix), pts, metric, r_max, Int)
            sort!(bars, by=bar -> bar.birth)
            for bar in bars
                annotation = CS.map_cycle(Y, pts, bar.simplex_list, bar.coeff_list)
                i, j = bar.simplex_list[end]
                println(io_int, "$run,$D,$(bar.birth),$i,$j,$(j - i),\"$(vec_string(annotation))\"")
            end
            @printf("run %d, duration %.2f: %d samples (%.1f s)\n", run, D, i1 - i0 + 1, time() - t1)
            flush(stdout); flush(io); flush(io_int)
        end
    end
    close(io); close(io_int)
    println("wrote $path_main")
end

main(ARGS)
