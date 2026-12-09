#!/usr/bin/env julia
#
# T1. Consecutive-distance report of the curve hypothesis audit.
#
# Builds the same RefinedEquidistantTrajectory ([X; TX], after the stride) and the same metric
# DynamicDistance(d, C) as utb_trajectory_space_from_trajectory in the signature drivers, and
# calls the package's own max_consecutive_distance and curve_hypothesis_violations
# (count of consecutive pairs with d >= r). Adds per-class counts and maxima from an
# edge-class file (edge_classes.py) and, for the stored random subsegments, the fraction of
# segments of each length that contain at least one violating consecutive pair.
#
# julia --project=<code>/period_doubling/julia consecutive_report.jl \
#   --positions P.csv --tangents T.csv --boxsize 0.3 --sb-radius 1 [--C c] [--stride 1] \
#   --report-radii 0.001 --grid-heatmap <stored>_rank_heatmap_rank0.csv \
#   [--edges edges.csv] [--starts <stored>_segment_starts.csv] --out-dir DIR

include(joinpath(@__DIR__, "cha_common.jl"))

function main(args)
    o = parse_cli(args, Dict(
        "positions" => "", "tangents" => "", "boxsize" => "", "sb-radius" => "1", "C" => "",
        "stride" => "1", "report-radii" => "", "grid-heatmap" => "", "r-max" => "", "r-subdivisions" => "",
        "edges" => "", "starts" => "", "out-dir" => "", "label" => ""))
    isempty(o["out-dir"]) && error("--out-dir is required")
    mkpath(o["out-dir"])
    stride = parse(Int, o["stride"])
    X, TX = load_lift(o["positions"], o["tangents"], stride)
    d, N = size(X)
    C = isempty(o["C"]) ? parse(Float64, o["boxsize"]) * parse(Float64, o["sb-radius"]) : parse(Float64, o["C"])
    metric = DynamicDistance(d, C)
    tr = RefinedEquidistantTrajectory([X; TX])
    M = tr.trajectory

    report_radii = parse_floats(o["report-radii"])
    grid = if !isempty(o["grid-heatmap"])
        read_radius_grid(o["grid-heatmap"])
    elseif !isempty(o["r-max"])
        collect(range(0.0, parse(Float64, o["r-max"]); length=parse(Int, o["r-subdivisions"])))
    else
        Float64[]
    end
    radii = sort(unique([report_radii; grid]))

    ne = N - 1
    cls, sub = read_edge_classes(o["edges"], ne)
    dc = [metric(@view(M[:, k]), @view(M[:, k+1])) for k in 1:ne]
    pos = [norm(@view(X[:, k]) .- @view(X[:, k+1])) for k in 1:ne]
    dir = [C * norm(@view(TX[:, k]) .- @view(TX[:, k+1])) for k in 1:ne]

    mcd = max_consecutive_distance(tr, metric)
    @assert isapprox(mcd, maximum(dc); rtol=0, atol=1e-15)

    # per-edge file
    open(joinpath(o["out-dir"], "consecutive_distances.csv"), "w") do io
        println(io, "edge_index,i,j,class,subclass,d_C,position_part,direction_part")
        for k in 1:ne
            println(io, "$k,$k,$(k+1),$(cls[k]),$(sub[k]),$(dc[k]),$(pos[k]),$(dir[k])")
        end
    end

    classes = ["flow", "cylinder", "seam", "jump", "corner_fill", "other", "unknown"]
    present = [c for c in classes if any(==(c), cls)]
    subclasses = sort(unique(filter(!isempty, sub)))

    class_stats = Dict{String,Any}()
    for c in [present; subclasses]
        idx = c in subclasses ? findall(==(c), sub) : findall(==(c), cls)
        isempty(idx) && continue
        k = idx[argmax(dc[idx])]
        class_stats[c] = Dict(
            "n_edges" => length(idx),
            "d_C_min" => minimum(dc[idx]), "d_C_median" => sort(dc[idx])[cld(length(idx), 2)],
            "d_C_max" => dc[k], "argmax_edge" => k,
            "position_part_at_argmax" => pos[k], "direction_part_at_argmax" => dir[k],
            "position_part_max" => maximum(pos[idx]), "direction_part_max" => maximum(dir[idx]))
    end

    # violations by radius
    rows = Any[]
    open(joinpath(o["out-dir"], "violations_by_radius.csv"), "w") do io
        println(io, "radius,is_reported,package_violations," * join(["violations_" * c for c in present], ",") * ",below_bound")
        for r in radii
            pv = curve_hypothesis_violations(tr, metric, r)
            per = [count(k -> cls[k] == c && dc[k] >= r, 1:ne) for c in present]
            @assert sum(per) == pv
            below = !(r > mcd)
            println(io, "$r,$(r in report_radii),$pv," * join(per, ",") * ",$below")
            push!(rows, (r, pv, per, below))
        end
    end

    above = filter(r -> r > mcd, grid)
    smallest_grid_above = isempty(above) ? nothing : minimum(above)

    # stored subsegments
    seg_summary = Dict{String,Any}()
    if !isempty(o["starts"])
        lens, starts = read_segment_starts(o["starts"])
        # prefix counts of violating pairs, per radius, to test a segment in O(1)
        open(joinpath(o["out-dir"], "segments_affected.csv"), "w") do io
            println(io, "radius,is_reported,segment_length,n_segments,n_affected,fraction_affected")
            for r in radii
                v = cumsum([0; [dc[k] >= r ? 1 : 0 for k in 1:ne]])
                for L in lens
                    st = starts[L]
                    # segment s:s+L-1 uses the consecutive pairs s..s+L-2
                    na = count(s -> v[s+L-1] - v[s] > 0, st)
                    println(io, "$r,$(r in report_radii),$L,$(length(st)),$na,$(na / length(st))")
                    if r in report_radii
                        seg_summary[string(r)] = get(seg_summary, string(r), Dict{String,Any}())
                        seg_summary[string(r)][string(L)] = na / length(st)
                    end
                end
            end
        end
    end

    reported = Dict{String,Any}()
    for (r, pv, per, below) in rows
        r in report_radii || continue
        reported[string(r)] = Dict("package_violations" => pv, "n_consecutive_pairs" => ne,
            "per_class" => Dict(zip(present, per)), "below_bound" => below,
            "fraction_segments_affected_by_length" => get(seg_summary, string(r), nothing))
    end
    summary = Dict(
        "label" => o["label"], "positions" => o["positions"], "tangents" => o["tangents"],
        "stride" => stride, "C" => C, "dim" => d, "n_samples" => N, "n_consecutive_pairs" => ne,
        "edge_classes_file" => o["edges"],
        "max_consecutive_distance_package" => mcd,
        "consecutive_d_C_min" => minimum(dc), "consecutive_d_C_median" => sort(dc)[cld(ne, 2)],
        "position_part_max" => maximum(pos), "direction_part_max" => maximum(dir),
        "per_class" => class_stats,
        "reported_radii" => reported,
        "grid_min" => isempty(grid) ? nothing : minimum(grid), "grid_max" => isempty(grid) ? nothing : maximum(grid),
        "grid_all_below_bound" => isempty(grid) ? nothing : all(r -> !(r > mcd), grid),
        "smallest_grid_radius_above_bound" => smallest_grid_above,
        "convention" => "package_violations = curve_hypothesis_violations(tr, d, r) = #{k : d(p_k, p_k+1) >= r}; below_bound = (r <= max consecutive distance)")
    write_json(joinpath(o["out-dir"], "consecutive_summary.json"), summary)

    println("C=$C N=$N stride=$stride max consecutive d_C=$(fmt(mcd)) min=$(fmt(minimum(dc))) median=$(fmt(sort(dc)[cld(ne,2)]))")
    for c in [present; subclasses]
        haskey(class_stats, c) || continue
        s = class_stats[c]
        println("  $c: n=$(s["n_edges"]) max=$(fmt(s["d_C_max"])) (pos $(fmt(s["position_part_at_argmax"])), C*dir $(fmt(s["direction_part_at_argmax"])))")
    end
    for (r, pv, per, below) in rows
        r in report_radii || continue
        println("  r=$r: violations $pv/$ne per class $(Dict(zip(present, per))) below_bound=$below")
    end
    println("  smallest grid radius above bound: $smallest_grid_above")
end

main(ARGS)
