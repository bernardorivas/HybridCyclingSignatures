#!/usr/bin/env julia
#
# Cycling signatures of the integrate-and-fire clouds in one fixed cubical comparison space.
#
# The comparison space is built once from a separate point set (--space-dir, --space-base) with sb_cubical_vr_comparison_space_via_cover. Each cloud is wrapped in a RefinedEquidistantTrajectory and evaluated in that space with the metric DynamicDistance(2, C). TrajectorySpace is a plain struct, so the package accepts a comparison space built from a point set other than the trajectory.
#
# Usage:
#   julia --project=/abs/code/period_doubling/julia run_cycling_signatures.jl \
#     --clouds-dir /abs/clouds --segments /abs/segments.csv \
#     --space-dir /abs/comparison_space --space-base tube \
#     --boxsize 0.04 --sb-radius 1 --C 0.3183098861837907 --r-max 0.3 --field 2 \
#     --case-regex '^a[023456]' --out-dir /abs/signatures/tube
#
# Outputs in --out-dir: comparison_space.txt, boxes.csv, signatures.csv, rank_grid.csv.
#
# With --rescale-positions true (the default) positions are passed to the package in units of the box size: x' = x / boxsize, package boxsize 1, metric DynamicDistance(2, C / boxsize), radii divided by boxsize. The boxes and the distances are the same up to this change of unit, and births are written in the original unit. The reason is that edge_boxes(::SBCubicalComparisonSpace, x1, x2) forwards unscaled positions to edge_boxes_sphere_bundle (comparison-space.jl, line 434) for edges whose end boxes are not adjacent, which is consistent only for boxsize 1. With --rescale-positions false the data are passed unchanged.

import Pkg
Pkg.activate(normpath(joinpath(@__DIR__, "..", "..", "period_doubling", "julia")); io=devnull)

using CyclingSignatures
using DelimitedFiles
using LinearAlgebra
using Printf


function parse_cli(args)
    opts = Dict{String,String}(
        "clouds-dir" => "", "segments" => "", "space-dir" => "", "space-base" => "tube",
        "boxsize" => "0.04", "sb-radius" => "1", "C" => "0.3183098861837907", "r-max" => "0.3",
        "field" => "2", "n-radii" => "301", "case-regex" => ".", "out-dir" => "", "rescale-positions" => "true",
    )
    i = 1
    while i <= length(args)
        key = args[i][3:end]
        haskey(opts, key) || error("Unknown argument: $(args[i])")
        opts[key] = args[i+1]
        i += 2
    end
    for key in ("clouds-dir", "segments", "space-dir", "out-dir")
        isempty(opts[key]) && error("--$key is required")
        isabspath(opts[key]) || error("--$key must be an absolute path")
    end
    return opts
end


function load_lift(dir, base, position_unit)
    X = Matrix(transpose(readdlm(joinpath(dir, base * "_positions.csv"), ' ', Float64))) ./ position_unit
    TX = Matrix(transpose(readdlm(joinpath(dir, base * "_tangents.csv"), ' ', Float64)))
    size(X) == size(TX) || error("positions/tangents shape mismatch for $base")
    for i in 1:size(TX, 2)
        @views TX[:, i] ./= norm(TX[:, i])
    end
    return [X; TX]
end


# Box index of a point, with the formulas of edge_boxes(::SBCubicalComparisonSpace, ...).
function box_index(p, boxsize, sb_radius)
    d = div(length(p), 2)
    s = sb_radius / norm(p[d+1:end], Inf)
    return ntuple(i -> i <= d ? round(Int, p[i] / boxsize) : round(Int, s * p[i]), 2d)
end


function main(args)
    opts = parse_cli(args)
    boxsize = parse(Float64, opts["boxsize"])
    sb_radius = parse(Int, opts["sb-radius"])
    C = parse(Float64, opts["C"])
    r_max = parse(Float64, opts["r-max"])
    p = parse(Int, opts["field"])
    n_radii = parse(Int, opts["n-radii"])
    case_regex = Regex(opts["case-regex"])
    out_dir = opts["out-dir"]
    mkpath(out_dir)
    rescale = opts["rescale-positions"] == "true"
    unit = rescale ? boxsize : 1.0          # length unit of the positions passed to the package
    pkg_boxsize = boxsize / unit
    pkg_r_max = r_max / unit

    M_space = load_lift(opts["space-dir"], opts["space-base"], unit)
    comparison_space = sb_cubical_vr_comparison_space_via_cover(M_space, pkg_boxsize, sb_radius)
    b1 = betti_1(comparison_space)
    boxes = comparison_space.carrier.pts
    box_set = Set(Tuple(c) for c in eachcol(boxes))
    writedlm(joinpath(out_dir, "boxes.csv"), transpose(boxes), ',')
    open(joinpath(out_dir, "comparison_space.txt"), "w") do io
        println(io, "space_points=$(joinpath(opts["space-dir"], opts["space-base"]))")
        println(io, "n_space_points=$(size(M_space, 2))")
        println(io, "boxsize=$boxsize")
        println(io, "sb_radius=$sb_radius")
        println(io, "C=$C")
        println(io, "r_max=$r_max")
        println(io, "field=FF{$p}")
        println(io, "n_boxes=$(size(boxes, 2))")
        println(io, "beta1_Y=$b1")
        println(io, "case_regex=$(opts["case-regex"])")
        println(io, "rescale_positions=$rescale")
    end
    println("comparison space: $(size(boxes, 2)) boxes, beta_1(Y) = $b1")

    metric = DynamicDistance(2, C / unit)
    radii = collect(range(0.0, r_max; length=n_radii))
    rows = readdlm(opts["segments"], ',', String; skipstart=1)

    sig_io = open(joinpath(out_dir, "signatures.csv"), "w")
    grid_io = open(joinpath(out_dir, "rank_grid.csv"), "w")
    println(sig_io, "case,segment_id,start,length,n_points_outside_Y,n_bars,rank_at_r_max,first_birth,births,seconds,error")
    println(grid_io, "case,segment_id," * join((@sprintf("%.6f", r) for r in radii), ","))

    current_case = ""
    M = zeros(4, 0)
    trajectory_space = nothing
    for k in 1:size(rows, 1)
        case, seg_id = rows[k, 1], rows[k, 2]
        occursin(case_regex, case) || continue
        start, len = parse(Int, rows[k, 3]), parse(Int, rows[k, 4])
        if case != current_case
            M = load_lift(opts["clouds-dir"], case, unit)
            trajectory_space = TrajectorySpace(RefinedEquidistantTrajectory(M), comparison_space, metric, pkg_r_max)
            current_case = case
        end
        stop = start + len - 1
        n_outside = count(i -> !(box_index(view(M, :, i), pkg_boxsize, sb_radius) in box_set), start:stop)
        births = Float64[]
        err = ""
        t0 = time()
        try
            sig = cycling_signature(trajectory_space, start:stop, pkg_r_max; field=FF{p})
            births = unit .* collect(Float64, sig.birth_vector)
        catch e
            err = replace(first(split(sprint(showerror, e), '\n')), "," => ";")
        end
        seconds = time() - t0
        first_birth = isempty(births) ? "" : string(births[1])
        println(sig_io, "$case,$seg_id,$start,$len,$n_outside,$(length(births)),$(length(births)),$first_birth,$(join(births, ';')),$(round(seconds, digits=4)),$err")
        ranks = isempty(err) ? [count(<=(r), births) for r in radii] : fill(-1, n_radii)
        println(grid_io, "$case,$seg_id," * join(ranks, ","))
        flush(sig_io)
        flush(grid_io)
        @printf("%-36s %-6s start=%5d len=%5d outside=%4d births=%s %s (%.2fs)\n", case, seg_id, start, len, n_outside, isempty(births) ? "none" : join(round.(births, digits=5), ";"), err, seconds)
        flush(stdout)
    end
    close(sig_io)
    close(grid_io)
end


main(ARGS)
