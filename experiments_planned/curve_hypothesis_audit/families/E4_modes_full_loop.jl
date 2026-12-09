#!/usr/bin/env julia
#
# E4 curve hypothesis audit, full-loop runs (period_family_common_tube/cycling_rank_common_tube.jl).
#
# For every boxsize b given, rebuilds the comparison space of the stored E4 run (cover of the period-1 lift, or of the union with the daughter lift when the daughter is not fully covered), r_max = min(b, C / sb_radius), and for each trajectory (daughter, then period1) the closed loop as the stored run uses it: the samples 1:N, consecutive pairs (k, k+1) for k < N, and the closing pair (1, N) as an ordinary pair that enters at its length (the E4 driver passes the segment 1:N; it does not add a consecutive edge from N to 1).
#
# Modes curve, split, cloud and fields as in E4_modes_common.jl. Only pairs with d_C <= emax = min(r_max, --edge-cap) are mapped; every stored birth of E4 is <= 0.0691, so with --edge-cap 0.1 the births are exact up to emax, and the rank at a stored radius above emax is reported only when it is already beta_1(Y) at emax (ranks are nondecreasing).
#
# Package calls used as references: max_consecutive_distance and curve_hypothesis_violations on RefinedEquidistantTrajectory(M, collect(1:N+1)) with DynamicDistance(d, C), as the stored run builds them.
#
# julia --project=<code>/period_doubling/julia E4_modes_full_loop.jl --gamma-base G --gamma-lift-dir GD [--daughter-base D --daughter-lift-dir DD] \
#   --boxsizes 0.45,0.6 --C 1 [--sb-radius 1] [--fields 2,43,3] [--edge-cap 0.1] [--modes curve,split,cloud] \
#   --stored-prefixes P1[,P2] --out-dir DIR

include(joinpath(@__DIR__, "E4_modes_common.jl"))

function read_stored(prefixes)
    births = Dict{Tuple{Float64,String,String},Tuple{Vector{Float64},Int,Int}}()   # (b, traj, field) => (births, beta, rank_at_r_max)
    ranks = Dict{Tuple{Float64,String,String},Vector{Tuple{Float64,Int}}}()
    ints = Dict{Tuple{Float64,String},Vector{Tuple{Float64,Int,Int,Vector{Int}}}}()
    for pre in prefixes
        f = pre * "_births.csv"
        if isfile(f)
            for ln in readlines(f)[2:end]
                isempty(strip(ln)) && continue
                c = splitcsv(ln)
                births[(parse(Float64, c[1]), c[2], c[3])] = (parse_births(c[8]), parse(Int, c[6]), parse(Int, c[7]))
            end
        end
        f = pre * "_rank_vs_radius.csv"
        if isfile(f)
            for ln in readlines(f)[2:end]
                isempty(strip(ln)) && continue
                c = split(ln, ",")
                push!(get!(ranks, (parse(Float64, c[1]), String(c[2]), String(c[3])), Tuple{Float64,Int}[]), (parse(Float64, c[6]), parse(Int, c[7])))
            end
        end
        f = pre * "_integer_bars.csv"
        if isfile(f)
            for ln in readlines(f)[2:end]
                isempty(strip(ln)) && continue
                c = splitcsv(ln)
                ann = isempty(c[9]) ? Int[] : parse.(Int, split(c[9], ";"))
                push!(get!(ints, (parse(Float64, c[1]), c[2]), Tuple{Float64,Int,Int,Vector{Int}}[]), (parse(Float64, c[5]), parse(Int, c[6]), parse(Int, c[7]), ann))
            end
        end
    end
    return births, ranks, ints
end

function main(args)
    o = parse_cli(args, Dict("gamma-base" => "", "gamma-lift-dir" => "", "daughter-base" => "", "daughter-lift-dir" => "",
        "boxsizes" => "", "C" => "1.0", "sb-radius" => "1", "fields" => "2,43,3", "edge-cap" => "0.1",
        "modes" => "curve,split,cloud", "stored-prefixes" => "", "out-dir" => ""))
    out = o["out-dir"]; isempty(out) && error("--out-dir is required")
    mkpath(out)
    boxsizes = parse_floats(o["boxsizes"])
    C = parse(Float64, o["C"]); sb_radius = parse(Int, o["sb-radius"])
    primes = parse.(Int, split(o["fields"], ","))
    cap = parse(Float64, o["edge-cap"])
    modes = String.(split(o["modes"], ","))
    stored_births, stored_ranks, stored_ints = read_stored(String.(split(o["stored-prefixes"], ",")))

    gamma = load_unit_lift(o["gamma-base"])
    has_d = !isempty(o["daughter-base"])
    daughter = has_d ? load_unit_lift(o["daughter-base"]) : nothing
    trajs = Tuple{String,Matrix{Float64},String,String}[("period1", gamma, o["gamma-lift-dir"], o["gamma-base"])]
    has_d && pushfirst!(trajs, ("daughter", daughter, o["daughter-lift-dir"], o["daughter-base"]))
    d = div(size(gamma, 1), 2)
    metric = DynamicDistance(d, C)
    emax_all = maximum(min(b, C / sb_radius, cap) for b in boxsizes)

    # per trajectory: edges, classes, package consecutive quantities
    tinfo = Dict{String,Any}()
    for (name, M, ldir, base) in trajs
        t0 = time()
        n = size(M, 2)
        cls, sub = read_edge_classes(joinpath(ldir, "edges_stride1.csv"), n - 1)
        kinds = read_tags_kinds(joinpath(ldir, "tags.csv"))
        length(kinds) == n || error("tags of $name: $(length(kinds)) samples, lift has $n")
        EI, EJ, EL, ne = e4_edges(M, metric, emax_all, 1, n)
        tr = RefinedEquidistantTrajectory(M, collect(1:n+1))
        h_open = max_consecutive_distance(tr, metric)
        d_close = metric(@view(M[:, n]), @view(M[:, 1]))
        tinfo[name] = (M=M, n=n, cls=cls, sub=sub, kinds=kinds, EI=EI, EJ=EJ, EL=EL, ne=ne, tr=tr, h_open=h_open,
            d_close=d_close, h_closed=max(h_open, d_close), base=base)
        @printf("%s: N = %d, consecutive edges %d, other pairs with d_C <= %g: %d, package max_consecutive_distance %.9g, closing pair %.9g (%s -> %s), %.1f s\n",
            name, n, ne, emax_all, length(EI) - ne, h_open, d_close, kinds[n], kinds[1], time() - t0)
        flush(stdout)
    end

    for b in boxsizes
        bdir = joinpath(out, "b$(b)")
        if isdir(bdir) && !isempty(readdir(bdir))
            println("exists, skipped: $bdir"); continue
        end
        mkpath(bdir)
        t0 = time()
        Y, yinfo = e4_full_loop_space(gamma, daughter, b, sb_radius)
        beta = betti_1(Y)
        r_max = min(b, C / sb_radius)
        emax = min(r_max, cap)
        @printf("boxsize %g: beta1(Y) = %d, %d boxes, union = %s, r_max = %g, emax = %g (%.1f s)\n", b, beta, size(CS.carrier(Y).pts, 2), string(yinfo["union"]), r_max, emax, time() - t0)
        flush(stdout)
        if beta == 0
            write_json(joinpath(bdir, "skipped.json"), Dict("reason" => "beta1(Y) = 0")); continue
        end
        for (name, _, _, _) in trajs
            ti = tinfo[name]
            t1 = time()
            sel = [collect(1:ti.ne); [e for e in ti.ne+1:length(ti.EI) if ti.EL[e] <= emax]]
            EI = ti.EI[sel]; EJ = ti.EJ[sel]; EL = ti.EL[sel]; ne = ti.ne
            A, boxdist, corr, rep = e4_map_edges(Y, ti.M, EI, EJ, beta)
            t_map = time() - t1
            maps = rep["n_sb_annotation_differs"] > 0 ? ["literal", "corrected"] : ["literal"]
            # radii of interest
            sb = [get(stored_births, (b, name, "F$p"), (Float64[], beta, -1))[1] for p in primes]
            sint = get(stored_ints, (b, name), Tuple{Float64,Int,Int,Vector{Int}}[])
            grid = sort(unique(vcat([first.(get(stored_ranks, (b, name, "F$p"), Tuple{Float64,Int}[])) for p in primes]...)))
            above = filter(r -> r > ti.h_open, grid)
            r_above = isempty(above) ? NaN : minimum(above)
            roi = sort(unique(filter(isfinite, vcat(sb..., [x[1] for x in sint if x[1] <= emax], [ti.h_open, ti.h_closed, r_above, emax]))))
            roi = filter(r -> r <= emax, roi)
            U = E4DSU(ti.n, beta); stack = Int[]
            res = Dict{String,Any}()
            for mode in modes, mp in maps
                F = e4_filtration(mode, EL, ne, ti.cls)
                perm = sortperm(F)
                for p in primes
                    bl, vecs, _, rec = e4_pass(F, perm, EI, EJ, A, corr, mp == "corrected", beta, p, 1, ti.n, emax, roi, U, stack)
                    res["$(mode)|$(mp)|F$(p)"] = (births=bl, vecs=vecs, comps=rec)
                end
                if beta == 1
                    _, _, ev, rec = e4_pass(F, perm, EI, EJ, A, corr, mp == "corrected", 1, 0, 1, ti.n, emax, roi, U, stack)
                    res["$(mode)|$(mp)|Z"] = (events=ev, comps=rec)
                end
            end
            t_pass = time() - t1 - t_map
            # outputs
            open(joinpath(bdir, "$(name)_births.csv"), "w") do io
                println(io, "boxsize,trajectory,mode,map,field,beta1_Y,emax,n_births,births,cycle_vectors_raw,stored_births_le_emax")
                for mode in modes, mp in maps, (pi_, p) in enumerate(primes)
                    r = res["$(mode)|$(mp)|F$(p)"]
                    st = filter(<=(emax), sb[pi_])
                    println(io, "$b,$name,$mode,$mp,F$p,$beta,$emax,$(length(r.births)),$(csvq(join(r.births, ";"))),$(csvq(join([join(v, ";") for v in r.vecs], "|"))),$(csvq(join(st, ";")))")
                end
            end
            if beta == 1
                open(joinpath(bdir, "$(name)_integer_events.csv"), "w") do io
                    println(io, "boxsize,trajectory,mode,map,threshold,gcd_after,i,j,class_package_orientation")
                    for mode in modes, mp in maps
                        for (f, g, i, j, v) in res["$(mode)|$(mp)|Z"].events
                            println(io, "$b,$name,$mode,$mp,$f,$g,$i,$j,$v")
                        end
                    end
                end
            end
            open(joinpath(bdir, "$(name)_rank_grid.csv"), "w") do io
                println(io, "boxsize,trajectory,mode,map,field,radius,rank,stored_rank,computed,below_bound")
                for mode in modes, mp in maps, p in primes
                    r = res["$(mode)|$(mp)|F$(p)"]
                    for (rad, srank) in sort(get(stored_ranks, (b, name, "F$p"), Tuple{Float64,Int}[]))
                        k = count(<=(rad), r.births)
                        ok = rad <= emax || length(r.births) == beta
                        println(io, "$b,$name,$mode,$mp,F$p,$rad,$(ok ? k : "NA"),$srank,$(rad <= emax ? "exact" : (ok ? "saturated" : "not_computed")),$(rad <= ti.h_open)")
                    end
                end
            end
            open(joinpath(bdir, "$(name)_radii.csv"), "w") do io
                println(io, "boxsize,trajectory,radius,package_violations,below_bound,mode,map,n_components," * join(["rank_F$p" for p in primes], ",") * (beta == 1 ? ",gcd_Z" : ""))
                for (ri, rad) in enumerate(roi)
                    pv = curve_hypothesis_violations(ti.tr, metric, rad)
                    for mode in modes, mp in maps
                        rk = [count(<=(rad), res["$(mode)|$(mp)|F$(p)"].births) for p in primes]
                        comps = res["$(mode)|$(mp)|F$(primes[1])"].comps[ri]
                        gz = ""
                        if beta == 1
                            ev = res["$(mode)|$(mp)|Z"].events
                            gl = [g for (f, g, _, _, _) in ev if f <= rad]
                            gz = "," * string(isempty(gl) ? 0 : gl[end])
                        end
                        println(io, "$b,$name,$rad,$pv,$(rad <= ti.h_open),$mode,$mp,$comps," * join(rk, ",") * gz)
                    end
                end
            end
            # validation of mode curve (literal map) against the stored run
            val = Dict{String,Any}()
            for (pi_, p) in enumerate(primes)
                mine = res["curve|literal|F$(p)"].births
                st = filter(<=(emax), sb[pi_])
                same = length(mine) == length(st) && all(isapprox.(mine, st; atol=1e-12, rtol=1e-9))
                rk = get(stored_ranks, (b, name, "F$p"), Tuple{Float64,Int}[])
                ncell = 0; ndiff = 0
                for (rad, srank) in rk
                    rad <= emax || continue
                    ncell += 1
                    count(<=(rad), mine) == srank || (ndiff += 1)
                end
                val["F$p"] = Dict("births_equal_stored" => same, "curve_births" => mine, "stored_births_le_emax" => st,
                    "stored_births_all" => sb[pi_], "grid_cells_compared" => ncell, "grid_cells_differing" => ndiff)
            end
            if beta == 1 && !isempty(sint)
                srt = sort(filter(x -> x[1] <= emax, sint), by=x -> x[1])
                g = 0; seq = Any[]
                for (bb, i, j, ann) in srt
                    g2 = gcd(g, ann[1]); g2 != g && push!(seq, (bb, g2)); g = g2
                end
                mine = [(f, g) for (f, g, _, _, _) in res["curve|literal|Z"].events]
                val["Z_gcd_sequence"] = Dict("stored" => [[x[1], x[2]] for x in seq], "curve" => [[x[1], x[2]] for x in mine],
                    "equal" => length(seq) == length(mine) && all(isapprox(seq[k][1], mine[k][1]; atol=1e-12) && seq[k][2] == mine[k][2] for k in eachindex(seq)))
            end
            # consecutive-edge class maxima (same numbers as T1, restricted to this trajectory)
            dcons = EL[1:ne]
            pos = [norm(@view(ti.M[1:d, k]) .- @view(ti.M[1:d, k+1])) for k in 1:ne]
            dir = [C * norm(@view(ti.M[d+1:end, k]) .- @view(ti.M[d+1:end, k+1])) for k in 1:ne]
            cmax = Dict{String,Any}()
            for c in unique(ti.cls)
                idx = findall(==(c), ti.cls)
                k = idx[argmax(dcons[idx])]
                cmax[c] = Dict("n" => length(idx), "max" => dcons[k], "argmax_edge" => k, "position_part_at_max" => pos[k],
                    "direction_part_at_max" => dir[k], "position_part_max" => maximum(pos[idx]), "direction_part_max" => maximum(dir[idx]))
            end
            summary = Dict("boxsize" => b, "trajectory" => name, "lift" => ti.base, "n_samples" => ti.n, "dimension" => d, "stride" => 1,
                "C" => C, "sb_radius" => sb_radius, "beta1_Y" => beta, "n_boxes_Y" => size(CS.carrier(Y).pts, 2), "Y_is_union_cover" => yinfo["union"],
                "daughter_samples_covered_by_Y1" => yinfo["covered"], "r_max" => r_max, "emax" => emax,
                "n_edges_consecutive" => ne, "n_edges_other" => length(EI) - ne,
                "max_consecutive_distance_package" => ti.h_open, "closing_pair_distance" => ti.d_close,
                "closing_pair_kinds" => [ti.kinds[ti.n], ti.kinds[1]], "h_closed" => ti.h_closed,
                "consecutive_class_maxima" => cmax,
                "consecutive_max_box_distance" => Int(maximum(boxdist[1:ne])), "max_box_distance_all_edges" => Int(maximum(boxdist)),
                "edge_map_report" => rep, "edge_maps_run" => maps, "smallest_stored_radius_above_bound" => r_above,
                "radii_of_interest" => roi, "validation_curve_literal_vs_stored" => val,
                "timings_s" => Dict("map" => t_map, "passes" => t_pass))
            write_json(joinpath(bdir, "$(name)_summary.json"), summary)
            vs = join(["F$p " * (val["F$p"]["births_equal_stored"] ? "equal" : "DIFFERENT") * " ($(val["F$p"]["grid_cells_differing"])/$(val["F$p"]["grid_cells_compared"]) cells differ)" for p in primes], ", ")
            zs = haskey(val, "Z_gcd_sequence") ? (val["Z_gcd_sequence"]["equal"] ? ", Z gcd equal" : ", Z gcd DIFFERENT") : ""
            @printf("  b = %g %s: %d edges (%d consecutive), sb branch %d, annotation differs %d, map %.1f s, passes %.1f s; validation %s%s\n",
                b, name, length(EI), ne, rep["n_sb_branch"], rep["n_sb_annotation_differs"], t_map, t_pass, vs, zs)
            for p in primes
                bl = Dict(m => res["$(m)|literal|F$(p)"].births for m in modes)
                @printf("    F%d births: %s\n", p, join(["$m " * string(round.(bl[m], sigdigits=7)) for m in modes], "; "))
            end
            flush(stdout)
        end
    end
    println("done")
end

main(ARGS)
