#!/usr/bin/env julia
#
# Cycling ranks of given subsegments of a unit-direction lift, for several coefficient fields and several filtration thresholds.
#
# The existing driver run_subsegments.jl computes every signature over the default field F_2 with the filtration threshold r_max, and reads the rank at a radius r < r_max as the number of births at most r. This script calls the package directly, with the subsegment starts read from a *_segment_starts.csv file, so that the same trials can be recomputed over another field F_p and with the threshold set to the evaluation radius itself.
#
# It writes one row per (field, threshold, segment length, run) with the births, and prints beta_1 of the comparison space, the largest d_C distance of consecutive samples as computed by the package (max_consecutive_distance), and the number of consecutive pairs at distance at least the evaluation radius (curve_hypothesis_violations).
#
# Usage (absolute paths):
#   julia --project=period_doubling/julia experiments_planned/cycling_rank_by_field_and_threshold.jl \
#     --data-dir <dir with <base>_positions.csv and <base>_tangents.csv> --base <base> \
#     --boxsize 0.3 --sb-radius 1 --starts <..._segment_starts.csv> --lengths 270,300 \
#     --eval-radius 0.001 --thresholds 0.002,0.001 --fields 2,3 --out <new csv file>
#
# The output file is never overwritten.

using CyclingSignatures
using DelimitedFiles
using LinearAlgebra


function parse_cli(args)
    opts = Dict{String,String}()
    i = 1
    while i <= length(args)
        startswith(args[i], "--") || error("unexpected argument $(args[i])")
        i < length(args) || error("$(args[i]) requires a value")
        opts[args[i][3:end]] = args[i + 1]
        i += 2
    end
    for key in ("data-dir", "base", "boxsize", "sb-radius", "starts", "lengths", "eval-radius", "thresholds", "fields", "out")
        haskey(opts, key) || error("missing --$key")
    end
    return opts
end


function read_starts(path, lengths)
    starts = Dict{Int,Vector{Int}}(len => Int[] for len in lengths)
    for (k, line) in enumerate(eachline(path))
        k == 1 && continue
        fields = split(strip(line), ',')
        len = parse(Int, fields[1])
        haskey(starts, len) && push!(starts[len], parse(Int, fields[3]))
    end
    return starts
end


function main(args)
    opts = parse_cli(args)
    out = opts["out"]
    ispath(out) && error("refusing to overwrite $out")
    boxsize = parse(Float64, opts["boxsize"])
    sb_radius = parse(Int, opts["sb-radius"])
    lengths = parse.(Int, split(opts["lengths"], ","))
    eval_radius = parse(Float64, opts["eval-radius"])
    thresholds = parse.(Float64, split(opts["thresholds"], ","))
    primes = parse.(Int, split(opts["fields"], ","))

    X = Matrix(transpose(readdlm(joinpath(opts["data-dir"], opts["base"] * "_positions.csv"), ' ', Float64)))
    TX = Matrix(transpose(readdlm(joinpath(opts["data-dir"], opts["base"] * "_tangents.csv"), ' ', Float64)))
    for i in 1:size(TX, 2)
        @views TX[:, i] ./= norm(TX[:, i])
    end
    ts = utb_trajectory_space_from_trajectory(X, TX, boxsize, sb_radius; flt_max_heuristic=maximum(thresholds))
    traj = get_trajectory(ts)
    metric = get_metric(ts)
    println("base=$(opts["base"]) dim=$(size(X, 1)) samples=$(size(X, 2)) boxsize=$boxsize sb_radius=$sb_radius C=$(metric.c)")
    println("beta1_Y=$(betti_1(ts))")
    println("max_consecutive_distance=$(max_consecutive_distance(traj, metric))")
    println("curve_hypothesis_violations_at_eval_radius=$(curve_hypothesis_violations(traj, metric, eval_radius)) of $(size(X, 2) - 1) pairs, eval_radius=$eval_radius")

    starts = read_starts(opts["starts"], lengths)
    open(out, "w") do io
        println(io, "field_p,threshold,segment_length,run_index,start_index,rank_at_eval_radius,births")
        for p in primes, threshold in thresholds, len in lengths
            counts = zeros(Int, 4)
            for (j, start) in enumerate(starts[len])
                sig = cycling_signature(Val(:DistanceMatrix), ts, start:(start + len - 1), threshold; field=FF{p})
                rank = count(<=(eval_radius), sig.birth_vector)
                counts[min(rank, 3) + 1] += 1
                println(io, "$p,$threshold,$len,$j,$start,$rank,\"$(join(sig.birth_vector, ";"))\"")
            end
            println("field=F_$p threshold=$threshold length=$len runs=$(length(starts[len])) rank0=$(counts[1]) rank1=$(counts[2]) rank2=$(counts[3]) rank3_or_more=$(counts[4]) at r=$eval_radius")
            flush(stdout)
        end
    end
    println("wrote $out")
end


main(ARGS)
