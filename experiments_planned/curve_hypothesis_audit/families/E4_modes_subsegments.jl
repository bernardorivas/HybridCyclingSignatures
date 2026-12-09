#!/usr/bin/env julia
#
# E4 curve hypothesis audit, subsegment runs (period_family_common_tube/subsegment_rank_common_tube.jl).
#
# Rebuilds the comparison space of the stored run, Y = sb_cubical_vr_comparison_space_via_cover(hcat(period-1 lift, one-period loop, tiled lift), b, sb_radius), the metric DynamicDistance(d, C), and the stored segments i0:i1 (read from the stored <prefix>_subsegments.csv). For each segment, mode (curve, split, cloud), edge map and field, the births up to emax = --edge-cap, the rank and the number of components at each reported radius, and the package's violation count inside the segment (consecutive pairs of the segment with d_C >= r, the convention of curve_hypothesis_violations).
#
# julia --project=<code>/period_doubling/julia E4_modes_subsegments.jl --gamma-base G --loop-base L --tiled-base T --tiled-lift-dir TD \
#   --boxsize 0.45 --C 1 [--sb-radius 1] [--fields 2,43] [--edge-cap 0.15] [--report-radii 0.04,0.15] \
#   --stored-subsegments S.csv [--modes curve,split,cloud] --out-dir DIR

include(joinpath(@__DIR__, "E4_modes_common.jl"))

function main(args)
    o = parse_cli(args, Dict("gamma-base" => "", "loop-base" => "", "tiled-base" => "", "tiled-lift-dir" => "",
        "boxsize" => "", "C" => "1.0", "sb-radius" => "1", "fields" => "2,43", "edge-cap" => "0.15",
        "report-radii" => "0.04,0.15", "stored-subsegments" => "", "modes" => "curve,split,cloud", "out-dir" => ""))
    out = o["out-dir"]; isempty(out) && error("--out-dir is required")
    if isdir(out) && !isempty(readdir(out))
        error("refusing to write into the non-empty folder $out")
    end
    mkpath(out)
    b = parse(Float64, o["boxsize"]); C = parse(Float64, o["C"]); sb_radius = parse(Int, o["sb-radius"])
    primes = parse.(Int, split(o["fields"], ","))
    cap = parse(Float64, o["edge-cap"])
    rr = sort(parse_floats(o["report-radii"]))
    modes = String.(split(o["modes"], ","))

    t0 = time()
    gamma = load_unit_lift(o["gamma-base"]); loop = load_unit_lift(o["loop-base"]); M = load_unit_lift(o["tiled-base"])
    n = size(M, 2); d = div(size(M, 1), 2)
    metric = DynamicDistance(d, C)
    Y = sb_cubical_vr_comparison_space_via_cover(hcat(gamma, loop, M), b, sb_radius)
    beta = betti_1(Y)
    r_max = min(b, C / sb_radius)
    emax = min(r_max, cap)
    maximum(rr) <= emax || error("every reported radius must be <= emax = $emax")
    tr = RefinedEquidistantTrajectory(M, collect(1:n+1))
    h_open = max_consecutive_distance(tr, metric)
    cls, sub = read_edge_classes(joinpath(o["tiled-lift-dir"], "edges_stride1.csv"), n - 1)
    @printf("tiled lift: N = %d, beta1(Y) = %d (%d boxes), r_max = %g, emax = %g, package max_consecutive_distance %.9g (%.1f s)\n",
        n, beta, size(CS.carrier(Y).pts, 2), r_max, emax, h_open, time() - t0)
    flush(stdout)

    # stored segments
    segs = Dict{Tuple{Int,Float64},Tuple{Int,Int}}()
    stored = Dict{Tuple{Int,Float64,String},Vector{Float64}}()
    for ln in readlines(o["stored-subsegments"])[2:end]
        isempty(strip(ln)) && continue
        c = splitcsv(ln)
        key = (parse(Int, c[1]), parse(Float64, c[2]))
        segs[key] = (parse(Int, c[3]), parse(Int, c[4]))
        stored[(key[1], key[2], c[8])] = parse_births(c[14])
    end
    keys_sorted = sort(collect(keys(segs)))
    lo = minimum(s[1] for s in values(segs)); hi = maximum(s[2] for s in values(segs))

    t1 = time()
    EI, EJ, EL, ne = e4_edges(M, metric, emax, lo, hi)
    # consecutive edge k of the edge list is the pair (lo + k - 1, lo + k); classes of the full tiled lift
    cls_l = cls[lo:hi-1]
    A, boxdist, corr, rep = e4_map_edges(Y, M, EI, EJ, beta)
    maps = rep["n_sb_annotation_differs"] > 0 ? ["literal", "corrected"] : ["literal"]
    @printf("edges: %d consecutive + %d other pairs with d_C <= %g in %d:%d; sb branch %d, annotation differs %d (%.1f s)\n",
        ne, length(EI) - ne, emax, lo, hi, rep["n_sb_branch"], rep["n_sb_annotation_differs"], time() - t1)
    flush(stdout)
    dcons = [metric(@view(M[:, k]), @view(M[:, k+1])) for k in 1:n-1]

    U = E4DSU(n, beta); stack = Int[]
    rows = Any[]
    nval = 0; nval_eq = 0
    for mode in modes, mp in maps
        t2 = time()
        F = e4_filtration(mode, EL, ne, cls_l)
        perm = sortperm(F)
        for key in keys_sorted, p in primes
            i0, i1 = segs[key]
            bl, _, _, rec = e4_pass(F, perm, EI, EJ, A, corr, mp == "corrected", beta, p, i0, i1, emax, rr, U, stack)
            st = filter(<=(emax), get(stored, (key[1], key[2], "F$p"), Float64[]))
            if mode == "curve" && mp == "literal"
                nval += 1
                (length(bl) == length(st) && all(isapprox.(bl, st; atol=1e-12, rtol=1e-9))) && (nval_eq += 1)
            end
            viol = [count(k -> dcons[k] >= r, i0:i1-1) for r in rr]
            push!(rows, (key[1], key[2], i0, i1, p, mode, mp, bl, st, [count(<=(r), bl) for r in rr], [count(<=(r), st) for r in rr], rec, viol))
        end
        @printf("mode %s, %s map: %d segments x %d fields in %.1f s\n", mode, mp, length(keys_sorted), length(primes), time() - t2)
        flush(stdout)
    end
    open(joinpath(out, "segments_modes.csv"), "w") do io
        println(io, "run,target_duration,start_index,end_index,n_samples,field,mode,map,births_le_emax,stored_births_le_emax," *
            join(["rank_r$(r)" for r in rr], ",") * "," * join(["stored_rank_r$(r)" for r in rr], ",") * "," *
            join(["n_components_r$(r)" for r in rr], ",") * "," * join(["package_violations_r$(r)" for r in rr], ","))
        for (run, D, i0, i1, p, mode, mp, bl, st, rk, srk, rec, viol) in rows
            println(io, "$run,$D,$i0,$i1,$(i1 - i0 + 1),F$p,$mode,$mp,$(csvq(join(bl, ";"))),$(csvq(join(st, ";")))," *
                join(rk, ",") * "," * join(srk, ",") * "," * join(rec, ",") * "," * join(viol, ","))
        end
    end
    # runs with rank >= 1 per (mode, map, field, radius, duration), next to the stored counts
    durs = sort(unique(k[2] for k in keys_sorted))
    open(joinpath(out, "rank_ge1_counts.csv"), "w") do io
        println(io, "mode,map,field,radius,target_duration,runs_rank_ge1,stored_runs_rank_ge1,runs")
        for mode in modes, mp in maps, p in primes, (ri, r) in enumerate(rr), D in durs
            sel = [x for x in rows if x[6] == mode && x[7] == mp && x[5] == p && x[2] == D]
            println(io, "$mode,$mp,F$p,$r,$D,$(count(x -> x[10][ri] >= 1, sel)),$(count(x -> x[11][ri] >= 1, sel)),$(length(sel))")
        end
    end
    seg_aff = Dict(string(r) => count(key -> count(k -> dcons[k] >= r, segs[key][1]:segs[key][2]-1) > 0, keys_sorted) for r in rr)
    cmax = Dict{String,Any}()
    pos = [norm(@view(M[1:d, k]) .- @view(M[1:d, k+1])) for k in 1:n-1]
    dir = [C * norm(@view(M[d+1:end, k]) .- @view(M[d+1:end, k+1])) for k in 1:n-1]
    for c in unique(cls)
        idx = findall(==(c), cls); k = idx[argmax(dcons[idx])]
        cmax[c] = Dict("n" => length(idx), "max" => dcons[k], "argmax_edge" => k, "position_part_at_max" => pos[k], "direction_part_at_max" => dir[k],
            "position_part_max" => maximum(pos[idx]), "direction_part_max" => maximum(dir[idx]))
    end
    summary = Dict("lift" => o["tiled-base"], "n_samples" => n, "dimension" => d, "stride" => 1, "boxsize" => b, "sb_radius" => sb_radius,
        "C" => C, "beta1_Y" => beta, "n_boxes_Y" => size(CS.carrier(Y).pts, 2), "r_max" => r_max, "emax" => emax,
        "max_consecutive_distance_package" => h_open, "consecutive_class_maxima" => cmax,
        "package_violations_full_lift" => Dict(string(r) => curve_hypothesis_violations(tr, metric, r) for r in rr),
        "n_segments" => length(keys_sorted), "segments_with_violating_pair" => seg_aff,
        "n_edges_consecutive" => ne, "n_edges_other" => length(EI) - ne, "edge_map_report" => rep, "edge_maps_run" => maps,
        "max_box_distance_all_edges" => Int(maximum(boxdist)),
        "validation_curve_literal_births_vs_stored" => Dict("n" => nval, "n_equal" => nval_eq), "report_radii" => rr)
    write_json(joinpath(out, "summary.json"), summary)
    println("validation curve literal vs stored births (<= emax): $nval_eq / $nval equal")
    println("done")
end

main(ARGS)
