#!/usr/bin/env julia
#
# Why mode curve (union-find over all closing pairs) and the package differ on two noise segments of E1.
#
# For a segment, mode curve's first birth is the smallest d(p_i, p_j) over the pairs whose curve cycle (i, i+1, ..., j, i) has a nonzero annotation. The package keeps one vertex per connected component of the distance complex at r_max (the one of smallest distance), drops the component of (1, 1), and annotates only the curve cycle of that vertex. This script finds the pair that gives mode curve's birth, the component of the package's distance complex that contains it, that component's representative, both annotations, and the package's own births, all with the package's functions and the trajectory space of run_cycling_signatures.jl.
#
# julia --project=<code>/period_doubling/julia E1_check_component_rule.jl --clouds-dir D --space-dir D --space-base tube --boxsize 0.04 --sb-radius 1 --C c --r-max 0.3 \
#   --segments "case:start:length,case:start:length" --out FILE.json

include(joinpath(@__DIR__, "..", "cha_common.jl"))

function load_lift_e1(dir, base, unit)
    X = Matrix(transpose(readdlm(joinpath(dir, base * "_positions.csv"), ' ', Float64))) ./ unit
    TX = Matrix(transpose(readdlm(joinpath(dir, base * "_tangents.csv"), ' ', Float64)))
    for i in 1:size(TX, 2)
        @views TX[:, i] ./= norm(TX[:, i])
    end
    return [X; TX]
end

"""Annotation of the curve cycle (i, i+1, ..., j, i) over the integers, reduced mod 2 (the package's FF{2} value, since h1 is integral)."""
function annot(cs, pts, i, j)
    edges, coeffs = CS.curve_cycle(i, j; F=Int)
    return mod.(Int.(CS.map_cycle(cs, pts, edges, coeffs)), 2)
end

function main(args)
    o = parse_cli(args, Dict("clouds-dir" => "", "space-dir" => "", "space-base" => "tube", "boxsize" => "0.04", "sb-radius" => "1",
        "C" => "0.3183098861837907", "r-max" => "0.3", "segments" => "", "out" => ""))
    unit = parse(Float64, o["boxsize"])
    cs = sb_cubical_vr_comparison_space_via_cover(load_lift_e1(o["space-dir"], o["space-base"], unit), 1.0, parse(Int, o["sb-radius"]))
    metric = DynamicDistance(2, parse(Float64, o["C"]) / unit)
    thr = parse(Float64, o["r-max"]) / unit
    res = Any[]
    for spec in split(o["segments"], ",")
        case, s, L = split(spec, ":"); s = parse(Int, s); L = parse(Int, L)
        M = load_lift_e1(o["clouds-dir"], String(case), unit)
        ts = TrajectorySpace(RefinedEquidistantTrajectory(M), cs, metric, thr)
        pts = M[:, s:s+L-1]
        n = size(pts, 2)
        # all pairs (i, j), j >= i + 2, with their curve-cycle annotations, in order of distance
        pairs = Tuple{Float64,Int,Int}[]
        for j in 1:n, i in 1:j-2
            d = metric(@view(pts[:, i]), @view(pts[:, j]))
            d <= thr && push!(pairs, (d, i, j))
        end
        sort!(pairs)
        first_nz = nothing
        n_checked = 0
        for (d, i, j) in pairs
            n_checked += 1
            a = annot(cs, pts, i, j)
            if any(!=(0), a)
                first_nz = (d, i, j, collect(Int, Int.(a)))
                break
            end
        end
        # the package's distance complex and its components
        cc, labels = CS.dm_components_first_pass_implicit(pts, metric, thr)
        root(i, j) = labels[i, j] == 0 ? 0 : CS.find_root!(cc, labels[i, j])
        diag_root = root(1, 1)
        reps = CS.dm_components_implicit(pts, metric, thr)
        rep_info = Any[]
        for (i, j) in reps
            a = annot(cs, pts, i, j)
            push!(rep_info, Dict("i" => i, "j" => j, "d" => unit * metric(pts[:, i], pts[:, j]), "annotation" => collect(Int, Int.(a)), "root" => root(i, j)))
        end
        out = Dict{String,Any}("case" => case, "start" => s, "length" => L, "n_pairs_le_r_max" => length(pairs),
            "package_births" => unit .* collect(Float64, cycling_signature(ts, s:(s+L-1), thr).birth_vector),
            "package_representatives" => rep_info, "diagonal_component_root" => diag_root)
        if first_nz !== nothing
            d, i, j, a = first_nz
            r = root(i, j)
            out["curve_mode_pair"] = Dict("i" => i, "j" => j, "d" => unit * d, "annotation" => a, "root" => r,
                "in_diagonal_component" => r == diag_root)
            if r != diag_root
                rep = [x for x in rep_info if x["root"] == r]
                out["curve_mode_pair"]["component_representative"] = isempty(rep) ? nothing : rep[1]
            end
            # triangles (i, j, j+1) and (i, i+1, j) along a grid path of the distance complex: count the nonzero boundaries among the pairs of the component of the curve-mode pair
            nz = 0; tot = 0
            for (dd, a1, b1) in pairs
                root(a1, b1) == r || continue
                for (a2, b2) in ((a1, b1 + 1), (a1 + 1, b1))
                    (a2 < b2 && b2 <= n && a2 >= 1) || continue
                    labels[a2, b2] == 0 && continue
                    tot += 1
                    any(annot(cs, pts, a1, b1) .!= annot(cs, pts, a2, b2)) && (nz += 1)
                end
                tot >= 4000 && break
            end
            out["grid_neighbors_checked_in_component"] = tot
            out["grid_neighbors_with_different_annotation"] = nz
        end
        println(json_str(out)[1:min(end, 1500)])
        push!(res, out)
    end
    write_json(o["out"], res)
end

main(ARGS)
