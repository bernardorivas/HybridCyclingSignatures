#!/usr/bin/env julia
#
# Independent check of the package rank on a few cloud segments of the integrate-and-fire benchmark.
#
# This file shares no code with run_cycling_signatures.jl. It checks four things:
#   1. the first birth and the rank of selected segments in the comparison space built from the tube points, with positions in box units, over FF{2} and FF{3};
#   2. the boxes returned by edge_boxes(::SBCubicalComparisonSpace, x1, x2) for two points whose boxes are not adjacent, with positions in the original unit (box size 0.04) and in box units (box size 1);
#   3. the same segment evaluated with positions in the original unit;
#   4. the box path that replaces the reset edge of raw samples, and whether it runs through the cylinder half of the comparison space (position label y < 0).
#
# Usage:
#   julia --project=/abs/code/period_doubling/julia independent_package_rank.jl /abs/out-dir
#
# Output: <out-dir>/review/independent_package_rank.txt

using CyclingSignatures
using DelimitedFiles
using LinearAlgebra
using Printf

const BOXSIZE = 0.04
const SB_RADIUS = 1
const C = 1 / pi
const R_MAX = 0.3

function load_lift(dir, base)
    X = Matrix(transpose(readdlm(joinpath(dir, base * "_positions.csv"), ' ', Float64)))
    U = Matrix(transpose(readdlm(joinpath(dir, base * "_tangents.csv"), ' ', Float64)))
    return [X; U]
end

in_box_units(M) = [M[1:2, :] ./ BOXSIZE; M[3:4, :]]

function births_of(space, metric, r_max, M, range, field)
    ts = TrajectorySpace(RefinedEquidistantTrajectory(M), space, metric, r_max)
    sig = cycling_signature(ts, range, r_max; field=field)
    return collect(Float64, sig.birth_vector)
end

label_distance(a, b) = maximum(abs.(a .- b))

function reset_edge_route(space, M, start, stop)
    carrier = space.carrier
    steps = [norm(M[1:2, i+1] - M[1:2, i]) for i in start:stop-1]
    i = start + argmax(steps) - 1
    boxes = CyclingSignatures.edge_boxes(space, M[:, i], M[:, i+1])
    kept = [b for b in boxes if !isempty(searchsorted(eachcol(carrier.pts), b))]
    route = Vector{Vector{Int}}()
    n_replaced = 0
    for k in 1:length(kept)-1
        b1, b2 = kept[k], kept[k+1]
        if label_distance(b1, b2) <= 1
            push!(route, b1)
        else
            n_replaced += 1
            idx = CyclingSignatures.fix_edge(carrier, b1, b2)
            append!(route, [carrier.pts[:, j] for j in idx[1:end-1]])
        end
    end
    isempty(kept) || push!(route, kept[end])
    return i, length(boxes), length(kept), n_replaced, route
end

function main(out)
    mkpath(joinpath(out, "review"))
    io = open(joinpath(out, "review", "independent_package_rank.txt"), "w")
    say(s) = (println(s); println(io, s); flush(io); flush(stdout))

    seg_rows = readdlm(joinpath(out, "segments.csv"), ',', String; skipstart=1)
    segments = Dict((seg_rows[k, 1], seg_rows[k, 2]) => (parse(Int, seg_rows[k, 3]), parse(Int, seg_rows[k, 4])) for k in 1:size(seg_rows, 1))
    stored = Dict{Tuple{String,String},String}()
    for d in ("tube_main", "tube_noise", "tube_raw")
        for line in readlines(joinpath(out, "signatures", d, "signatures.csv"))[2:end]
            f = split(line, ',')
            stored[(String(f[1]), String(f[2]))] = String(f[8])
        end
    end

    tube = load_lift(joinpath(out, "comparison_space"), "tube")
    space = sb_cubical_vr_comparison_space_via_cover(in_box_units(tube), 1.0, SB_RADIUS)
    metric = DynamicDistance(2, C / BOXSIZE)
    say("comparison space in box units: $(size(space.carrier.pts, 2)) boxes, beta_1 = $(betti_1(space))")

    say("")
    say("1. first birth (original unit) and rank, positions in box units")
    say("case,segment,births_FF2,births_FF3_or_error,rank_FF2_at_0.05,rank_FF2_at_0.3,stored_first_birth")
    selection = [
        ("a2_exact_N0064", "a1.00"), ("a2_exact_N0016", "a1.00"), ("a6_fd_N0032", "a1.00"), ("a4_noise_N0064_sigma0p0020", "a1.00"),
        ("a3_translation_eta0p040", "a1.00"), ("a5early_fd_N0128", "a1.00"), ("a2_exact_N0064", "a0.75"), ("a2_exact_N0064", "a2.00"),
        ("a1_raw_within_N0128", "b1.00"), ("a1_raw_within_N0064", "b1.00"), ("a1_raw_across_N0032", "b1.00"),
    ]
    for (case, seg) in selection
        start, len = segments[(case, seg)]
        M = in_box_units(load_lift(joinpath(out, "clouds"), case))
        b2 = BOXSIZE .* births_of(space, metric, R_MAX / BOXSIZE, M, start:start+len-1, FF{2})
        b3 = try
            join(BOXSIZE .* births_of(space, metric, R_MAX / BOXSIZE, M, start:start+len-1, FF{3}), ";")
        catch e
            "error: " * replace(first(split(sprint(showerror, e), '\n')), "," => ";")
        end
        say("$case,$seg,$(join(b2, ';')),$b3,$(count(<=(0.05), b2)),$(count(<=(0.3), b2)),$(get(stored, (case, seg), "missing"))")
    end

    say("")
    say("2. edge_boxes for two points of A at parameters 0 and 0.125 (boxes not adjacent)")
    point(t) = [cos(pi * t) / pi, sin(pi * t) / pi, -sin(pi * t), cos(pi * t)]
    x1, x2 = point(0.0), point(0.125)
    space_original_unit = sb_cubical_vr_comparison_space_via_cover(tube, BOXSIZE, SB_RADIUS)
    say("end boxes by round(x / boxsize): $(round.(Int, x1[1:2] ./ BOXSIZE)) and $(round.(Int, x2[1:2] ./ BOXSIZE))")
    eb_original = CyclingSignatures.edge_boxes(space_original_unit, x1, x2)
    eb_box_units = CyclingSignatures.edge_boxes(space, in_box_units(reshape(x1, 4, 1))[:, 1], in_box_units(reshape(x2, 4, 1))[:, 1])
    say("positions in the original unit, box size 0.04: $(eb_original)")
    say("positions in box units, box size 1:           $(eb_box_units)")
    in_carrier(sp, b) = !isempty(searchsorted(eachcol(sp.carrier.pts), b))
    say("boxes in the carrier: original unit $(count(b -> in_carrier(space_original_unit, b), eb_original)) of $(length(eb_original)), box units $(count(b -> in_carrier(space, b), eb_box_units)) of $(length(eb_box_units))")

    say("")
    say("3. births with positions in the original unit (box size 0.04, metric DynamicDistance(2, C), r_max 0.3)")
    for (case, seg) in [("a2_exact_N0016", "a1.00"), ("a2_exact_N0064", "a1.00"), ("a6_fd_N0032", "a1.00")]
        start, len = segments[(case, seg)]
        M = load_lift(joinpath(out, "clouds"), case)
        b = births_of(space_original_unit, DynamicDistance(2, C), R_MAX, M, start:start+len-1, FF{2})
        say("$case,$seg,births=$(isempty(b) ? "none" : join(b, ';'))")
    end

    say("")
    say("4. box path that replaces the reset edge of raw samples (positions in box units)")
    for (case, seg) in [("a1_raw_within_N0128", "b1.00"), ("a1_raw_within_N0064", "b1.00"), ("a1_raw_within_N0256", "b1.00"), ("a1_raw_across_N0032", "b1.00"), ("a1_raw_across_N0016", "b1.00")]
        start, len = segments[(case, seg)]
        M = in_box_units(load_lift(joinpath(out, "clouds"), case))
        i, n_boxes, n_kept, n_replaced, route = reset_edge_route(space, M, start, start + len - 1)
        ys = [b[2] for b in route]
        say("$case,$seg: reset edge between samples $i and $(i+1), $n_boxes edge boxes, $n_kept in the carrier, $n_replaced gaps replaced by a shortest box path, route of $(length(route)) boxes, position label y from $(isempty(ys) ? "none" : minimum(ys)) to $(isempty(ys) ? "none" : maximum(ys)), boxes with y < 0: $(count(<(0), ys)), stored first birth: $(get(stored, (case, seg), "missing"))")
        say("  route (x, y | direction labels): " * join(["($(b[1]),$(b[2])|$(b[3]),$(b[4]))" for b in route], " "))
    end
    close(io)
end

main(ARGS[1])
