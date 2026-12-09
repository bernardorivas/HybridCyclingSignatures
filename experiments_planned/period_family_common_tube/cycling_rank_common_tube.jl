#!/usr/bin/env julia
#
# Steps D and E. Cycling signature of a closed period-m lift A and of the period-1 lift Gamma_1 in one cubical comparison space Y built around Gamma_1, over several coefficient fields.
#
# Inputs are unit-direction lifts <dir>/<base>_positions.csv and <dir>/<base>_tangents.csv (space-delimited, one sample per row). Both lifts are closed loops sampled once around; the last sample is followed by the first.
#
# For every boxsize b of --boxsizes:
#   Y_1(b)  = sb_cubical_vr_comparison_space_via_cover(Gamma_1 samples, b, sb_radius)
#   Y_U(b)  = the same construction on the union of the Gamma_1 and A samples
# The package does not require every trajectory point to lie in the comparison space: induced_one_chain silently drops boxes that are missing and patches the gap by a breadth-first path. The coverage of A by Y_1(b) is therefore reported, and the signatures are computed in Y_U(b), which equals Y_1(b) when the coverage is complete.
#
# Scale convention of the package (distance-matrix-persistence.jl): the filtration value of the pair (i, j) is the distance d(p_i, p_j), and a cycle is born at the smallest distance in its connected component of the sublevel set of the distance matrix. The radius reported here is this distance threshold t. Closed balls of radius t / 2 around two samples meet exactly when d <= t, so t corresponds to the offset radius t / 2.
#
# Admissible maximum: r_max = min(b, C / sb_radius). Up to this threshold two samples joined by an edge lie in equal or adjacent boxes in position, and their direction chord is at most 1 / sb_radius. Runs with --r-max-factors above 1 exceed it and are labeled as such in the output.
#
# With --signatures false only the tube table (beta_1 and coverage per boxsize) is computed.
#
# Outputs (CSV, new files only): <prefix>_tube.csv, <prefix>_births.csv, <prefix>_integer_bars.csv, <prefix>_rank_vs_radius.csv, <prefix>_metadata.txt.

import Pkg
Pkg.activate(joinpath(@__DIR__, "..", "..", "period_doubling", "julia"); io=devnull)

using CyclingSignatures
using DelimitedFiles
using LinearAlgebra
using Printf

const CS = CyclingSignatures

function parse_cli(args)
    opts = Dict{String,String}(
        "gamma-dir" => "", "gamma-base" => "",
        "daughter-dir" => "", "daughter-base" => "",
        "boxsizes" => "0.05,0.1,0.2",
        "sb-radius" => "1",
        "C" => "1.0",
        "fields" => "2,43,3",
        "r-max-factors" => "1",
        "r-subdivisions" => "201",
        "max-boxes" => "7000",
        "signatures" => "true",
        "out-dir" => "", "out-prefix" => "",
    )
    i = 1
    while i <= length(args)
        key = args[i]
        startswith(key, "--") || error("unexpected argument $key")
        key = key[3:end]
        haskey(opts, key) || error("unknown argument --$key")
        opts[key] = args[i+1]
        i += 2
    end
    for key in ("gamma-dir", "gamma-base", "out-dir", "out-prefix")
        isempty(opts[key]) && error("--$key is required")
    end
    return opts
end

function load_lift(dir, base)
    X = Matrix(transpose(readdlm(joinpath(dir, base * "_positions.csv"), ' ', Float64)))
    T = Matrix(transpose(readdlm(joinpath(dir, base * "_tangents.csv"), ' ', Float64)))
    size(X) == size(T) || error("positions and tangents differ in shape")
    for col in eachcol(T)
        col ./= norm(col)
    end
    return [X; T]
end

# The quantization of sb_cubical_vr_comparison_space_via_cover, repeated here to test coverage.
function quantize(M, boxsize, sb_radius)
    d = div(size(M, 1), 2)
    Q = Matrix{Int}(undef, size(M))
    Q[1:d, :] = round.(Int, M[1:d, :] ./ boxsize)
    Q[d+1:2d, :] = mapslices(v -> round.(Int, normalize(v, Inf) * sb_radius), M[d+1:2d, :], dims=1)
    return Q
end

function closed_consecutive_bound(M, metric)
    n = size(M, 2)
    return maximum(metric(view(M, :, i), view(M, :, i == n ? 1 : i + 1)) for i in 1:n)
end

vec_string(v) = join(Int.(collect(v)), ";")

function main(args)
    opts = parse_cli(args)
    boxsizes = parse.(Float64, split(opts["boxsizes"], ","))
    sb_radius = parse(Int, opts["sb-radius"])
    C = parse(Float64, opts["C"])
    primes = parse.(Int, split(opts["fields"], ","))
    factors = parse.(Float64, split(opts["r-max-factors"], ","))
    n_r = parse(Int, opts["r-subdivisions"])
    max_boxes = parse(Int, opts["max-boxes"])
    with_signatures = lowercase(opts["signatures"]) in ("true", "1", "yes")
    out_dir = opts["out-dir"]
    prefix = opts["out-prefix"]
    mkpath(out_dir)
    paths = Dict(name => joinpath(out_dir, "$(prefix)_$(name)") for name in ("tube.csv", "births.csv", "integer_bars.csv", "rank_vs_radius.csv", "metadata.txt"))
    for p in values(paths)
        ispath(p) && error("refusing to overwrite $p")
    end

    gamma = load_lift(opts["gamma-dir"], opts["gamma-base"])
    has_daughter = !isempty(opts["daughter-base"])
    daughter = has_daughter ? load_lift(opts["daughter-dir"], opts["daughter-base"]) : nothing
    d = div(size(gamma, 1), 2)
    metric = DynamicDistance(d, C)
    trajectories = Tuple{String,Matrix{Float64}}[("period1", gamma)]
    has_daughter && pushfirst!(trajectories, ("daughter", daughter))
    h = Dict(name => closed_consecutive_bound(M, metric) for (name, M) in trajectories)
    for (name, M) in trajectories
        @printf("%s: %d samples, closed consecutive bound h = %.6f (C = %g)\n", name, size(M, 2), h[name], C)
    end
    flush(stdout)

    io_tube = open(paths["tube.csv"], "w")
    io_births = open(paths["births.csv"], "w")
    io_int = open(paths["integer_bars.csv"], "w")
    io_rank = open(paths["rank_vs_radius.csv"], "w")
    println(io_tube, "boxsize,n_boxes_period1,beta1_period1_tube,daughter_samples_covered,daughter_samples,daughter_boxes_missing,n_boxes_union,beta1_union_tube,seconds")
    println(io_births, "boxsize,trajectory,field,r_max,admissible,beta1_Y,rank_at_r_max,births,cycling_vectors")
    println(io_int, "boxsize,trajectory,r_max,admissible,birth,i,j,index_gap,annotation")
    println(io_rank, "boxsize,trajectory,field,r_max,admissible,radius,rank")

    for b in boxsizes
        t0 = time()
        Q1 = unique(quantize(gamma, b, sb_radius), dims=2)
        n1 = size(Q1, 2)
        QU = has_daughter ? unique(hcat(Q1, quantize(daughter, b, sb_radius)), dims=2) : Q1
        nU = size(QU, 2)
        if max(n1, nU) > max_boxes
            println(io_tube, "$b,$n1,NA,NA,NA,NA,$nU,NA,NA")
            println("boxsize $b: $n1 and $nU boxes exceed --max-boxes $max_boxes, skipped")
            flush(stdout); flush(io_tube)
            continue
        end
        Y1 = sb_cubical_vr_comparison_space_via_cover(gamma, b, sb_radius)
        beta1_1 = betti_1(Y1)
        covered, n_daughter, missing_boxes = 0, 0, 0
        YU = Y1
        if has_daughter
            boxes1 = Set(eachcol(CS.carrier(Y1).pts))
            QA = quantize(daughter, b, sb_radius)
            n_daughter = size(QA, 2)
            covered = count(col -> col in boxes1, eachcol(QA))
            missing_boxes = count(col -> !(col in boxes1), eachcol(unique(QA, dims=2)))
            if covered < n_daughter
                YU = sb_cubical_vr_comparison_space_via_cover(hcat(gamma, daughter), b, sb_radius)
            end
        end
        beta1_U = betti_1(YU)
        seconds = time() - t0
        println(io_tube, "$b,$n1,$beta1_1,$covered,$n_daughter,$missing_boxes,$(size(CS.carrier(YU).pts, 2)),$beta1_U,$(round(seconds, digits=2))")
        @printf("boxsize %g: beta1(Y_1) = %d (%d boxes), coverage of daughter %d/%d, beta1(Y_U) = %d (%d boxes), %.1f s\n", b, beta1_1, n1, covered, n_daughter, beta1_U, size(CS.carrier(YU).pts, 2), seconds)
        flush(stdout); flush(io_tube)
        (beta1_U == 0 || !with_signatures) && continue

        r_admissible = min(b, C / sb_radius)
        for factor in factors
            r_max = factor * r_admissible
            admissible = factor <= 1
            radii = collect(range(0.0, r_max; length=n_r))
            for (name, M) in trajectories
                n = size(M, 2)
                traj = RefinedEquidistantTrajectory(M, collect(1:n+1))
                space = TrajectorySpace(traj, YU, metric, r_max)
                for p in primes
                    t1 = time()
                    sig = cycling_signature(space, 1:n, r_max; field=FF{p})
                    births = sig.birth_vector
                    vectors = join([vec_string(col) for col in eachcol(sig.cycling_matrix)], "|")
                    println(io_births, "$b,$name,F$p,$r_max,$admissible,$beta1_U,$(length(births)),\"$(join(births, ";"))\",\"$vectors\"")
                    for r in radii
                        println(io_rank, "$b,$name,F$p,$r_max,$admissible,$r,$(dimension(sig, r))")
                    end
                    @printf("  b = %g, r_max = %g, %s, F%d: rank %d, births %s (%.1f s)\n", b, r_max, name, p, length(births), string(round.(births, digits=6)), time() - t1)
                    flush(stdout)
                end
                # Integer annotation of every component of the sublevel set of the distance matrix, with the same internals and coefficient type Int.
                t1 = time()
                bars = CS.trajectory_barcode(Val(:DistanceMatrix), M, metric, r_max, Int)
                sort!(bars, by=bar -> bar.birth)
                for bar in bars
                    annotation = CS.map_cycle(YU, M, bar.simplex_list, bar.coeff_list)
                    i, j = bar.simplex_list[end]
                    println(io_int, "$b,$name,$r_max,$admissible,$(bar.birth),$i,$j,$(j - i),\"$(vec_string(annotation))\"")
                end
                @printf("  b = %g, r_max = %g, %s, Z: %d components (%.1f s)\n", b, r_max, name, length(bars), time() - t1)
                flush(stdout); flush(io_births); flush(io_int); flush(io_rank)
            end
        end
    end
    close(io_tube); close(io_births); close(io_int); close(io_rank)

    open(paths["metadata.txt"], "w") do io
        println(io, "Cycling rank in a common tube around the period-1 lift")
        println(io, "gamma=$(joinpath(opts["gamma-dir"], opts["gamma-base"]))")
        println(io, "daughter=$(has_daughter ? joinpath(opts["daughter-dir"], opts["daughter-base"]) : "none")")
        println(io, "boxsizes=$(join(boxsizes, ","))")
        println(io, "sb_radius=$sb_radius")
        println(io, "C=$C")
        println(io, "fields=$(join(primes, ","))")
        println(io, "r_max_factors=$(join(factors, ","))")
        println(io, "r_subdivisions=$n_r")
        println(io, "signatures=$with_signatures")
        for (name, M) in trajectories
            println(io, "samples_$name=$(size(M, 2))")
            println(io, "h_$name=$(h[name])")
        end
        println(io, "radius_convention=distance threshold t of the package; offset radius is t/2")
    end
    println("wrote $(out_dir)/$(prefix)_*")
end

main(ARGS)
