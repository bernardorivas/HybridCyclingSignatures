#!/usr/bin/env julia
#
# Independent check of T3 (signature_modes.jl). It does not include cha_common.jl and does not use
# union-find: for one segment, one radius and one mode it builds the graph of the edges present at that
# radius, takes a breadth-first spanning forest, computes the potential of every vertex along the
# forest (an edge traversed against its orientation i < j contributes -a(i, j)), and takes the rank over
# F_p of the values P(i) + a(i, j) - P(j) of the non-forest edges. The edge vectors a(i, j), i < j, are
# the package's annotate_chain(carrier, map_edge_to_cubes(cs, p_i, p_j)) reduced mod p (map literal),
# or the same with the positions divided by boxsize in the branch of box distance >= 2 (map corrected,
# written here again from the package sources). The result is compared with:
#   - the package's cycling_signature(ts, s:s+L-1, r_pkg; field=FF{p}) (mode curve only),
#   - T3's births files births_<mode><suffix>.csv in --t3-dir (all modes), rank at r = #births <= r.
# It also measures the antisymmetry of the edge map: a(j, i) computed from the reversed edge against
# -a(i, j).
#
# julia --project=<code>/period_doubling/julia independent_checks.jl --positions P --tangents T \
#   --boxsize 0.3 --sb-radius 1 --r-max R [--stride 1] --starts S.csv [--edges E.csv] \
#   --radii r1,r2,... [--r-pkg R2] [--field 2] [--modes curve,split,cloud] [--edge-map literal] \
#   [--t3-dir DIR --t3-suffix _literal] [--n-segments 40] [--seed 1] [--antisym-samples 2000] --out FILE.json

using CyclingSignatures
using DelimitedFiles
using LinearAlgebra
using Random
using Printf

const CS = CyclingSignatures

function getopts(args, d)
    o = copy(d)
    i = 1
    while i <= length(args)
        k = args[i][3:end]
        haskey(o, k) || error("unknown option --$k")
        o[k] = args[i+1]
        i += 2
    end
    return o
end

floats(s) = isempty(strip(s)) ? Float64[] : parse.(Float64, split(s, ","))

function rank_modp(vecs::Vector{Vector{Int}}, p::Int)
    piv = Int[]; basis = Vector{Int}[]
    for v0 in vecs
        v = mod.(copy(v0), p)
        for (b, q) in zip(basis, piv)
            f = v[q]
            f == 0 && continue
            v .= mod.(v .- f .* b, p)
        end
        q = findfirst(!=(0), v)
        q === nothing && continue
        v .= mod.(v .* invmod(v[q], p), p)
        push!(basis, v); push!(piv, q)
    end
    return length(basis)
end

function json(x)
    x isa Nothing && return "null"
    x isa Bool && return x ? "true" : "false"
    x isa Integer && return string(x)
    x isa AbstractFloat && return isfinite(x) ? repr(Float64(x)) : "null"
    x isa AbstractString && return "\"" * replace(x, "\"" => "'") * "\""
    x isa AbstractVector && return "[" * join(json.(x), ",") * "]"
    x isa AbstractDict && return "{" * join(["\"$(k)\":" * json(v) for (k, v) in sort(collect(x), by=t -> string(t[1]))], ",") * "}"
    return json(string(x))
end

function main(args)
    o = getopts(args, Dict("positions" => "", "tangents" => "", "boxsize" => "", "sb-radius" => "1", "r-max" => "",
        "stride" => "1", "starts" => "", "edges" => "", "radii" => "", "r-pkg" => "", "field" => "2",
        "modes" => "curve,split,cloud", "edge-map" => "literal", "t3-dir" => "", "t3-suffix" => "",
        "n-segments" => "40", "seed" => "1", "antisym-samples" => "2000", "antisym-radius" => "", "lengths" => "",
        "max-runs" => "", "out" => ""))
    p = parse(Int, o["field"])
    stride = parse(Int, o["stride"])
    boxsize = parse(Float64, o["boxsize"])
    sbf = parse(Float64, o["sb-radius"]); sbr = isinteger(sbf) ? Int(sbf) : sbf
    r_max = parse(Float64, o["r-max"])
    r_pkg = isempty(o["r-pkg"]) ? r_max : parse(Float64, o["r-pkg"])
    radii = floats(o["radii"])
    modes = String.(split(o["modes"], ","))
    emap = o["edge-map"]

    # lift, as the drivers load it
    X = Matrix(transpose(readdlm(o["positions"], ' ', Float64)))
    TX = Matrix(transpose(readdlm(o["tangents"], ' ', Float64)))
    for i in 1:size(TX, 2)
        TX[:, i] ./= norm(TX[:, i])
    end
    X = X[:, 1:stride:end]; TX = TX[:, 1:stride:end]
    d, N = size(X)
    ts = utb_trajectory_space_from_trajectory(X, TX, boxsize, sbr; flt_max_heuristic=r_max)
    cs = get_comparison_space(ts); car = CS.carrier(cs); beta = betti_1(ts)
    M = [X; TX]
    @assert M == get_trajectory(ts).trajectory
    C = boxsize * sbr
    dC(i, j) = max(norm(@view(X[:, i]) .- @view(X[:, j])), C * norm(@view(TX[:, i]) .- @view(TX[:, j])))
    met = get_metric(ts)
    rng = MersenneTwister(parse(Int, o["seed"]))
    for t in 1:200
        i, j = rand(rng, 1:N), rand(rng, 1:N)
        @assert abs(met(M[:, i], M[:, j]) - dC(i, j)) <= 1e-14
    end
    println("N=$N beta1=$beta C=$C field=F_$p edge map $emap")

    # edge maps
    function boxes_corrected(x1, x2)
        b1 = [i <= d ? round(Int, x1[i] / boxsize) : round(Int, sbr / norm(x1[d+1:end], Inf) * x1[i]) for i in 1:2d]
        b2 = [i <= d ? round(Int, x2[i] / boxsize) : round(Int, sbr / norm(x2[d+1:end], Inf) * x2[i]) for i in 1:2d]
        dist = maximum(abs.(b1 .- b2))
        dist == 0 && return [b1]
        dist == 1 && return [b1, b2]
        return CS.edge_boxes_sphere_bundle(x1[1:d] ./ boxsize, x2[1:d] ./ boxsize,
            normalize(x1[d+1:end], Inf), normalize(x2[d+1:end], Inf), sbr)
    end
    function chain_of(x1, x2)
        emap == "literal" && return CS.map_edge_to_cubes(cs, x1, x2)
        return CS.induced_one_chain(car, boxes_corrected(x1, x2))
    end
    cache = Dict{Tuple{Int,Int},Vector{Int}}()
    function avec(i, j)
        get!(cache, (i, j)) do
            a = CS.annotate_chain(car, chain_of(M[:, i], M[:, j]))
            mod.(Int.(collect(a)), p)
        end
    end

    # edge classes
    cls = fill("unknown", N - 1)
    if !isempty(o["edges"])
        for ln in readlines(o["edges"])[2:end]
            f = split(ln, ",")
            i = parse(Int, f[2]); j = parse(Int, f[3]); @assert j == i + 1
            cls[i] = String(f[4])
        end
    end

    # segments: a random sample of the stored ones
    rows = readdlm(o["starts"], ',', Int; skipstart=1)
    if !isempty(o["lengths"])
        keepL = Set(parse.(Int, split(o["lengths"], ",")))
        rows = rows[[r[1] in keepL for r in eachrow(rows)], :]
    end
    if !isempty(o["max-runs"])
        rows = rows[[r[2] <= parse(Int, o["max-runs"]) for r in eachrow(rows)], :]
    end
    nseg = min(parse(Int, o["n-segments"]), size(rows, 1))
    pick = rows[randperm(rng, size(rows, 1))[1:nseg], :]

    # T3 births
    t3 = Dict{String,Dict{Tuple{Int,Int},Vector{Float64}}}()
    if !isempty(o["t3-dir"])
        for m in modes
            f = joinpath(o["t3-dir"], "births_$(m)$(o["t3-suffix"]).csv")
            isfile(f) || continue
            dd = Dict{Tuple{Int,Int},Vector{Float64}}()
            for ln in readlines(f)[2:end]
                g = split(ln, ",")
                b = strip(g[5], '"')
                dd[(parse(Int, g[1]), parse(Int, g[2]))] = isempty(b) ? Float64[] : parse.(Float64, split(b, ";"))
            end
            t3[m] = dd
        end
    end

    rmax_check = maximum(radii)
    results = Any[]
    n_cmp = Dict{String,Int}(); n_bad = Dict{String,Int}()
    bump(k, ok) = (n_cmp[k] = get(n_cmp, k, 0) + 1; ok || (n_bad[k] = get(n_bad, k, 0) + 1))
    t0 = time()
    for row in eachrow(pick)
        L, run, s = row[1], row[2], row[3]
        e = s + L - 1
        # pairs of the segment, in local indices
        PI = Int[]; PJ = Int[]; PD = Float64[]
        for j in s:e, i in s:j-1
            dij = dC(i, j)
            if j == i + 1 || dij <= rmax_check
                push!(PI, i); push!(PJ, j); push!(PD, dij)
            end
        end
        pkg = nothing
        if "curve" in modes
            sig = cycling_signature(ts, s:e, r_pkg; field=CS.FF{p})
            pkg = Float64.(sig.birth_vector)
        end
        rec = Dict{String,Any}("length" => L, "run" => run, "start" => s)
        for m in modes, r in radii
            # edges present at r
            present = Int[]
            for t in eachindex(PI)
                i, j = PI[t], PJ[t]
                free = j == i + 1 && (m == "curve" || (m == "split" && (cls[i] == "flow" || cls[i] == "cylinder")))
                (free || PD[t] <= r) && push!(present, t)
            end
            adj = [Tuple{Int,Int}[] for _ in 1:L]
            for t in present
                push!(adj[PI[t]-s+1], (PJ[t] - s + 1, t)); push!(adj[PJ[t]-s+1], (PI[t] - s + 1, t))
            end
            P = [Int[] for _ in 1:L]; seen = falses(L); tree = Set{Int}()
            for root in 1:L
                seen[root] && continue
                seen[root] = true; P[root] = zeros(Int, beta); q = [root]
                while !isempty(q)
                    u = popfirst!(q)
                    for (v, t) in adj[u]
                        seen[v] && continue
                        seen[v] = true; push!(tree, t)
                        gu = u + s - 1; gv = v + s - 1
                        P[v] = gu < gv ? mod.(P[u] .+ avec(gu, gv), p) : mod.(P[u] .- avec(gv, gu), p)
                        push!(q, v)
                    end
                end
            end
            cyc = Vector{Int}[]
            for t in present
                t in tree && continue
                i, j = PI[t], PJ[t]
                push!(cyc, mod.(P[i-s+1] .+ avec(i, j) .- P[j-s+1], p))
            end
            rk = rank_modp(cyc, p)
            rec["$(m)_r$(r)"] = rk
            if m == "curve" && pkg !== nothing && r <= r_pkg
                pr = count(<=(r), pkg)
                rec["package_r$(r)"] = pr
                bump("curve_vs_package", pr == rk)
            end
            if haskey(t3, m) && haskey(t3[m], (L, run))
                tr = count(<=(r), t3[m][(L, run)])
                rec["T3_$(m)_r$(r)"] = tr
                bump("$(m)_vs_T3", tr == rk)
            end
        end
        push!(results, rec)
    end
    println("segments: $(round(time() - t0, digits=1)) s; comparisons ", n_cmp, "; differing ", n_bad)

    # antisymmetry of the edge map
    nas = parse(Int, o["antisym-samples"])
    ras = isempty(o["antisym-radius"]) ? rmax_check : parse(Float64, o["antisym-radius"])
    anti = Dict{String,Any}()
    for kind in ("consecutive", "pairs_le_radius")
        n = 0; nnz_sum = 0; nchain = 0; ntried = 0
        while n < nas && ntried < 200 * nas
            ntried += 1
            i = kind == "consecutive" ? rand(rng, 1:N-1) : rand(rng, 1:N-2)
            j = kind == "consecutive" ? i + 1 : rand(rng, i+2:N)
            (kind == "consecutive" || dC(i, j) <= ras) || continue
            n += 1
            a = avec(i, j)
            b = mod.(Int.(collect(CS.annotate_chain(car, chain_of(M[:, j], M[:, i])))), p)
            any(!=(0), mod.(a .+ b, p)) && (nnz_sum += 1)
            chain_of(M[:, j], M[:, i]) == -chain_of(M[:, i], M[:, j]) || (nchain += 1)
        end
        anti[kind] = Dict("n_sampled" => n, "n_annotation_not_antisymmetric" => nnz_sum, "n_chain_not_antisymmetric" => nchain)
    end
    println("antisymmetry: ", anti)

    # edges whose endpoint boxes are at Chebyshev distance >= 2: literal against corrected box lists
    boxof(x) = [i <= d ? round(Int, x[i] / boxsize) : round(Int, sbr / norm(x[d+1:end], Inf) * x[i]) for i in 1:2d]
    cols = eachcol(car.pts)
    function boundary_is_endpoints(ch, x1, x2)
        E = car.cplx.cells[1]; bnd = Dict{Int,Int}()
        for (e, c) in zip(ch.nzind, ch.nzval)
            v = E[e].vertices
            bnd[v[2]] = get(bnd, v[2], 0) + c; bnd[v[1]] = get(bnd, v[1], 0) - c
        end
        filter!(kv -> kv[2] != 0, bnd)
        i1 = searchsorted(cols, boxof(x1)); i2 = searchsorted(cols, boxof(x2))
        (length(i1) == 1 && length(i2) == 1) || return false
        return bnd == Dict(only(i2) => 1, only(i1) => -1)
    end
    bd2 = Dict("n" => 0, "literal_zero_chain" => 0, "literal_boundary_endpoints" => 0,
        "corrected_boundary_endpoints" => 0, "corrected_error" => 0, "annotation_differs" => 0,
        "literal_first_box_equals_endpoint_box" => 0)
    for j in 2:N, i in 1:j-1
        bd2["n"] >= 3000 && break
        (j == i + 1 || dC(i, j) <= rmax_check) || continue
        x1 = M[:, i]; x2 = M[:, j]
        maximum(abs.(boxof(x1) .- boxof(x2))) >= 2 || continue
        bd2["n"] += 1
        lit = CS.map_edge_to_cubes(cs, x1, x2)
        isempty(lit.nzind) && (bd2["literal_zero_chain"] += 1)
        boundary_is_endpoints(lit, x1, x2) && (bd2["literal_boundary_endpoints"] += 1)
        CS.edge_boxes(cs, x1, x2)[1] == boxof(x1) && (bd2["literal_first_box_equals_endpoint_box"] += 1)
        try
            cor = CS.induced_one_chain(car, boxes_corrected(x1, x2))
            boundary_is_endpoints(cor, x1, x2) && (bd2["corrected_boundary_endpoints"] += 1)
            a1 = mod.(Int.(collect(CS.annotate_chain(car, lit))), p); a2 = mod.(Int.(collect(CS.annotate_chain(car, cor))), p)
            a1 != a2 && (bd2["annotation_differs"] += 1)
        catch
            bd2["corrected_error"] += 1
        end
    end
    println("box distance >= 2 (pairs with d_C <= $rmax_check, at most 3000): ", bd2)

    summary = Dict("positions" => o["positions"], "field" => p, "edge_map" => emap, "beta1" => beta, "N" => N,
        "r_max_trajectory_space" => r_max, "r_pkg" => r_pkg, "radii" => radii, "modes" => modes,
        "n_segments" => nseg, "comparisons" => n_cmp, "differing" => n_bad, "antisymmetry" => anti, "box_distance_ge2" => bd2,
        "t3_dir" => o["t3-dir"], "t3_suffix" => o["t3-suffix"], "segments" => results)
    open(io -> println(io, json(summary)), o["out"], "w")
end

main(ARGS)
