#!/usr/bin/env julia
#
# Independent review of the F_43 recomputation of E1 (2026-11-19), part 2: births of modes curve and cloud in the tube, over F_2 and F_43, with rank code written for this review.
#
# Shared with the reviewed code: only the package's comparison-space constructor, map_edge_to_cubes and annotate_chain (read-only), which define the edge annotations. Not shared: union-find, mod-p bases, E1_modes.jl, cha_common.jl. Y is built from the tube points with positions in units of the box size, as run_cycling_signatures.jl does with --rescale-positions true, and the boxes are compared with the stored boxes.csv.
# For a segment and a filtration (curve: consecutive edges at 0, other pairs at their d_C; cloud: every pair at its d_C), the birth over F_p is the smallest filtration value v at which the graph of the edges with value <= v has a fundamental cycle with annotation nonzero mod p. beta_1(Y) = 1, so there is at most one birth. It is found by bisection over the sorted distinct filtration values (the rank is nondecreasing), with a breadth-first spanning forest and integer potentials mod p at each step. Pairs with d_C > edge-max are not mapped.
#
# julia --project=<code>/period_doubling/julia f43_review_modes.jl --e1-out <E1 output dir> --segments a1.00,b1.25 [--edge-max 0.3] --out <file.csv>

import Pkg
Pkg.activate(normpath(joinpath(@__DIR__, "..", "..", "period_doubling", "julia")); io=devnull)
using CyclingSignatures
using DelimitedFiles, LinearAlgebra, Printf
const CS = CyclingSignatures

function opts(args)
    o = Dict("e1-out" => "", "segments" => "a1.00,b1.25", "edge-max" => "0.3", "out" => "", "case-regex" => ".")
    for i in 1:2:length(args)
        k = args[i][3:end]; haskey(o, k) || error("unknown $(args[i])"); o[k] = args[i+1]
    end
    return o
end

function load(dir, base, unit)
    X = Matrix(transpose(readdlm(joinpath(dir, base * "_positions.csv"), ' ', Float64))) ./ unit
    TX = Matrix(transpose(readdlm(joinpath(dir, base * "_tangents.csv"), ' ', Float64)))
    for i in 1:size(TX, 2)
        TX[:, i] ./= norm(TX[:, i])
    end
    return [X; TX]
end

function read_table(path)
    A = readdlm(path, ',', String; header=true)
    hdr = vec(A[2]); D = A[1]
    return [Dict(hdr[j] => D[i, j] for j in eachindex(hdr)) for i in 1:size(D, 1)]
end

# birth over F_p for edges (a, b, value, annotation)
function birth(n, ea, eb, ev, ann, p)
    vals = sort(unique(ev))
    isempty(vals) && return Inf
    function has_class(vmax)
        adj = [Tuple{Int,Int}[] for _ in 1:n]   # (neighbor, annotation of the traversal)
        for k in eachindex(ea)
            ev[k] <= vmax || continue
            push!(adj[ea[k]], (eb[k], ann[k])); push!(adj[eb[k]], (ea[k], -ann[k]))
        end
        pot = fill(typemin(Int), n)
        for root in 1:n
            pot[root] == typemin(Int) || continue
            pot[root] = 0; queue = [root]; h = 1
            while h <= length(queue)
                u = queue[h]; h += 1
                for (v, a) in adj[u]
                    if pot[v] == typemin(Int)
                        pot[v] = mod(pot[u] + a, p); push!(queue, v)
                    end
                end
            end
        end
        for k in eachindex(ea)
            ev[k] <= vmax || continue
            mod(pot[ea[k]] + ann[k] - pot[eb[k]], p) != 0 && return true
        end
        return false
    end
    has_class(vals[end]) || return Inf
    lo, hi = 1, length(vals)
    while lo < hi
        mid = (lo + hi) >>> 1
        has_class(vals[mid]) ? (hi = mid) : (lo = mid + 1)
    end
    return vals[lo]
end

pb(s) = isempty(strip(s)) ? Inf : parse(Float64, split(s, ";")[1])
cap(x, c) = x > c ? Inf : x
eqb(x, y, c) = (x = cap(x, c); y = cap(y, c); (isinf(x) && isinf(y)) || (isfinite(x) && isfinite(y) && abs(x - y) <= 1e-12 * max(abs(y), 1e-6)))
first_ext(b) = (floor(b / 0.001) + 1) * 0.001

function main(args)
    o = opts(args)
    e1 = o["e1-out"]; F = joinpath(e1, "f43_2026-11-19")
    isfile(o["out"]) && error("$(o["out"]) exists")
    boxsize = 0.04; unit = boxsize; C = 0.3183098861837907; edge_max0 = parse(Float64, o["edge-max"])
    Msp = load(joinpath(e1, "comparison_space"), "tube", unit)
    cs = sb_cubical_vr_comparison_space_via_cover(Msp, boxsize / unit, 1)
    car = CS.carrier(cs)
    stored_boxes = Matrix(transpose(readdlm(joinpath(e1, "signatures", "tube_main", "boxes.csv"), ',', Int)))
    stored_boxes == car.pts || error("boxes differ from the stored run")
    size(car.h1, 1) == 1 || error("beta_1 != 1")
    println("Y: $(size(car.pts, 2)) boxes, beta_1 = 1, boxes equal to the stored run")
    want = Set(split(o["segments"], ","))
    segs = [r for r in read_table(joinpath(e1, "segments.csv")) if r["segment_id"] in want && occursin(Regex(o["case-regex"]), r["case"])]
    ref = Dict{Tuple{String,String},Dict{String,String}}()
    for run in ("tube_main", "tube_noise", "tube_raw")
        for (lab, path) in (("m43", joinpath(F, "modes_F43", run, "segment_audit.csv")), ("m2", joinpath(F, "modes_F2", run, "segment_audit.csv")))
            for r in read_table(path)
                k = (r["case"], r["segment_id"]); d = get!(ref, k, Dict{String,String}())
                d["$(lab)_curve"] = r["births_curve_literal"]; d["$(lab)_cloud"] = r["births_cloud_literal"]
            end
        end
    end
    for (lab, path) in (("p43", joinpath(F, "package_tube_F43", "signatures.csv")), ("p2", joinpath(F, "package_tube_F2", "signatures.csv")))
        for r in read_table(path)
            ref[(r["case"], r["segment_id"])]["$(lab)"] = r["births"]
        end
    end
    io = open(o["out"], "w")
    println(io, "case,segment_id,length,n_edges,n_map_errors,curve_F2,curve_F43,cloud_F2,cloud_F43,pkg_F2,pkg_F43,modes_curve_F43,modes_cloud_F43,modes_curve_F2,modes_cloud_F2,curve_F43_eq_pkg_F43,curve_F43_eq_modes,cloud_F43_eq_modes,curve_F2_eq_pkg_F2,cloud_F2_eq_modes,F43_eq_F2,h,t_ext,edge_max,curve_rank_text_F2,curve_rank_text_F43,cloud_rank_text_F2,cloud_rank_text_F43")
    cache = ("", zeros(0, 0))
    tot = Dict("n" => 0, "curve_pkg" => 0, "curve_modes" => 0, "cloud_modes" => 0, "curve2_pkg2" => 0, "cloud2_modes2" => 0, "f43_f2" => 0)
    t0 = time()
    for s in segs
        case = s["case"]
        if cache[1] != case
            cache = (case, load(joinpath(e1, "clouds"), case, unit))
        end
        M = cache[2]; a0 = parse(Int, s["start"]); L = parse(Int, s["length"])
        P = M[:, a0:a0+L-1]
        hseg = maximum(unit * max(norm(P[1:2, k] - P[1:2, k+1]), (C / unit) * norm(P[3:4, k] - P[3:4, k+1])) for k in 1:L-1)
        t_ext = first_ext(hseg)
        edge_max = max(edge_max0, t_ext + 0.001)   # births are exact up to edge_max, which covers t_ext
        ea = Int[]; eb = Int[]; d = Float64[]; ann = Int[]; nerr = 0
        for i in 1:L-1, j in i+1:L
            dist = unit * max(norm(P[1:2, i] - P[1:2, j]), (C / unit) * norm(P[3:4, i] - P[3:4, j]))
            (dist <= edge_max || j == i + 1) || continue
            v = try
                Int(CS.annotate_chain(car, CS.map_edge_to_cubes(cs, P[:, i], P[:, j]))[1])
            catch
                nerr += 1; continue
            end
            push!(ea, i); push!(eb, j); push!(d, dist); push!(ann, v)
        end
        curve_v = [eb[k] == ea[k] + 1 ? 0.0 : d[k] for k in eachindex(d)]
        cl = Dict{Int,Float64}(); cu = Dict{Int,Float64}()
        for p in (2, 43)
            cu[p] = birth(L, ea, eb, curve_v, ann, p)
            # cloud: a consecutive edge longer than edge-max enters at its length, beyond the evaluated range
            cl[p] = birth(L, ea, eb, d, ann, p)
            cl[p] > edge_max && (cl[p] = Inf)
            cu[p] > edge_max && (cu[p] = Inf)
        end
        r = ref[(case, s["segment_id"])]
        pk43 = pb(r["p43"]); pk2 = pb(r["p2"]); mc43 = pb(r["m43_curve"]); mcl43 = pb(r["m43_cloud"]); mc2 = pb(r["m2_curve"]); mcl2 = pb(r["m2_cloud"])
        c1 = eqb(cu[43], pk43, min(edge_max, 0.3)); c2 = eqb(cu[43], mc43, edge_max); c3 = eqb(cl[43], mcl43, edge_max); c4 = eqb(cu[2], pk2, min(edge_max, 0.3)); c5 = eqb(cl[2], mcl2, edge_max)
        c6 = (cu[43] == cu[2] || (isinf(cu[43]) && isinf(cu[2]))) && (cl[43] == cl[2] || (isinf(cl[43]) && isinf(cl[2])))
        tot["n"] += 1; tot["curve_pkg"] += c1; tot["curve_modes"] += c2; tot["cloud_modes"] += c3; tot["curve2_pkg2"] += c4; tot["cloud2_modes2"] += c5; tot["f43_f2"] += c6
        f(x) = isinf(x) ? "" : repr(x)
        println(io, join([case, s["segment_id"], L, length(ea), nerr, f(cu[2]), f(cu[43]), f(cl[2]), f(cl[43]), r["p2"], r["p43"], r["m43_curve"], r["m43_cloud"], r["m2_curve"], r["m2_cloud"], c1, c2, c3, c4, c5, c6, repr(hseg), repr(t_ext), repr(edge_max),
            Int(cu[2] <= t_ext), Int(cu[43] <= t_ext), Int(cl[2] <= t_ext), Int(cl[43] <= t_ext)], ","))
        flush(io)
        @printf("%s %s L=%d edges=%d err=%d curve43=%s cloud43=%s pkg43=%s ok=%s (%.0f s)\n", case, s["segment_id"], L, length(ea), nerr, f(cu[43]), f(cl[43]), r["p43"], string((c1, c2, c3, c4, c5, c6)), time() - t0)
        flush(stdout)
    end
    close(io)
    println("TOTALS ", tot)
end

main(ARGS)
