#!/usr/bin/env julia
#
# Windowed copy of T3 (curve_hypothesis_audit/signature_modes.jl) for the E5 family audit.
# signature_modes.jl itself is not modified. Differences, none of which changes a rank:
#   1. Only pairs (i, j) with j - i <= W - 1 are listed and mapped, where W (--window, default the
#      largest stored segment length) bounds the stored segments: a segment s:s+L-1 with L <= W
#      contains no other pair, so every birth of every stored segment is the same as with the
#      global pair list. This keeps the cascade lifts (about 24000 samples, 17 million pairs with
#      d_C <= 0.45) within memory: there about 1.1 million pairs are left.
#   2. The segment passes read the edges in filtration order from arrays permuted once (same
#      order, same results, sequential memory access).
#   3. Triangles of diameter <= r are sampled among samples within the window of the first
#      vertex, and only those whose three pairs are listed are evaluated (the others are counted
#      as skipped); repair statistics are over the listed pairs only.
# The summary records the window under the key "window".
#
# T3. Signature ranks with and without the curve hypothesis, in the same comparison space Y.
#
# The trajectory space is built exactly as the drivers build it:
#   utb_trajectory_space_from_trajectory(X, TX, boxsize, sb_radius; flt_max_heuristic=r_max)
# after the stride, so the cover Y, its cohomology basis h1 and the metric d_C (C = boxsize *
# sb_radius) are those of the stored run. Every edge (p_i, p_j), i < j, is sent to Y by the
# package's map_edge_to_cubes and annotated by annotate_chain (h1 * chain, reduced mod p): a
# vector a(i, j) in F_p^beta1. For a segment of samples and a filtration of the edges, the rank
# at radius r is the rank of the span of the sums of a around the fundamental cycles of the
# graph of the edges with filtration value <= r (union-find with vector-valued potentials,
# edges added in order of filtration value, so one pass gives the rank at every radius).
#
# Scale convention: an edge enters at its length d_C(p_i, p_j), as the births of the package
# do, and the rank at r counts the births <= r (CyclingSignatures.dimension).
#
# Modes:
#   curve  every consecutive edge (k, k+1) enters at 0 whatever its length; other edges at
#          their length. Reimplementation of the package (it takes, for every pair (i, j) with
#          d <= r, the cycle (i, i+1, ..., j, i)), used for validation.
#   split  a consecutive edge enters at 0 only if its class is flow or cylinder; jump, seam,
#          corner_fill and other consecutive edges enter at their length, like all other pairs.
#   cloud  every edge enters at its length (graph of the Vietoris-Rips filtration, no curve
#          hypothesis).
#
# Edge maps (--edge-maps, default literal,corrected): every mode is run with each map and its
# outputs carry the suffix _literal or _corrected (births_split_corrected.csv, ...).
#   literal    the package's map_edge_to_cubes. For endpoint boxes at Chebyshev distance >= 2,
#              edge_boxes(::SBCubicalComparisonSpace) calls edge_boxes_sphere_bundle with the
#              positions not divided by boxsize (comparison-space.jl line 434).
#   corrected  the same with the positions divided by boxsize in that branch (cha_common.jl).
# The two maps coincide on edges whose endpoint boxes are equal or adjacent. Validation against
# the stored outputs uses curve_literal.
#
# julia --project=<code>/period_doubling/julia signature_modes.jl --positions P --tangents T \
#   --boxsize 0.3 --sb-radius 1 --r-max 0.002 [--stride 1] --grid-heatmap H.csv \
#   --report-radii 0.001 --starts S.csv [--edges E.csv] [--stored-births B.csv] \
#   [--edge-max r] [--ext-r-max r --ext-subdivisions n] [--modes curve,split,cloud] \
#   [--field 2] [--max-rank 1] [--package-check 20] [--tri-samples 2000] [--tri-radii ...] \
#   --out-dir DIR

include(joinpath(@__DIR__, "..", "cha_common.jl"))
using Random
using SparseArrays

# ---------------------------------------------------------------------------
# mod-p linear algebra
# ---------------------------------------------------------------------------
modp(x, p) = mod(x, p)
function invmod_p(a, p)
    return invmod(mod(a, p), p)
end

mutable struct Basis
    vecs::Vector{Vector{Int}}
    piv::Vector{Int}
end
Basis() = Basis(Vector{Int}[], Int[])

"""Reduce c in place against the basis; returns true and adds c if independent."""
function add_if_independent!(B::Basis, c::Vector{Int}, p::Int)
    for (b, q) in zip(B.vecs, B.piv)
        f = c[q]
        if f != 0
            @inbounds for t in eachindex(c)
                c[t] = mod(c[t] - f * b[t], p)
            end
        end
    end
    q = findfirst(!=(0), c)
    q === nothing && return false
    inv = invmod_p(c[q], p)
    for t in eachindex(c)
        c[t] = mod(c[t] * inv, p)
    end
    push!(B.vecs, copy(c)); push!(B.piv, q)
    return true
end

# ---------------------------------------------------------------------------
# union-find with potentials in F_p^beta
# ---------------------------------------------------------------------------
struct DSU
    parent::Vector{Int}
    size::Vector{Int}
    off::Matrix{Int}     # off[:, v] = P(v) - P(parent(v))
end
DSU(n, beta) = DSU(collect(1:n), ones(Int, n), zeros(Int, beta, n))

function reset!(U::DSU, a, b)
    @inbounds for v in a:b
        U.parent[v] = v; U.size[v] = 1
        for t in axes(U.off, 1); U.off[t, v] = 0; end
    end
end

"""Returns the root of v and writes P(v) relative to the root into pv (with path compression)."""
function find!(U::DSU, v::Int, pv::Vector{Int}, p::Int, stack::Vector{Int})
    empty!(stack)
    x = v
    while U.parent[x] != x
        push!(stack, x)
        x = U.parent[x]
    end
    root = x
    # compress from the node nearest the root down to v
    fill!(pv, 0)
    for idx in length(stack):-1:1
        y = stack[idx]
        par = U.parent[y]
        if par != root
            @inbounds for t in axes(U.off, 1)
                U.off[t, y] = mod(U.off[t, y] + U.off[t, par], p)
            end
            U.parent[y] = root
        end
    end
    if v != root
        @inbounds for t in axes(U.off, 1); pv[t] = U.off[t, v]; end
    end
    return root
end

# ---------------------------------------------------------------------------
# edge mapping and repair statistics
# ---------------------------------------------------------------------------
function box_of(x, d, boxsize, sb_radius)
    b = Vector{Int}(undef, 2d)
    nrm = norm(@view(x[d+1:end]), Inf)
    for i in 1:d
        b[i] = round(Int, x[i] / boxsize)
        b[d+i] = round(Int, sb_radius / nrm * x[d+i])
    end
    return b
end

"""Edge statistics computed with a box list (literal or corrected edge map) and the membership and
gap rules of induced_one_chain (CubicalVRCarrier), without changing them."""
function edge_stats(cs, car, p, q, d, boxsize, sb_radius, map::Symbol)
    b1 = box_of(p, d, boxsize, sb_radius); b2 = box_of(q, d, boxsize, sb_radius)
    boxdist = maximum(abs.(b1 .- b2))
    eb = map === :literal ? edge_boxes_literal(cs, p, q) : edge_boxes_corrected(cs, p, q)
    first_box_mismatch = eb[1] != b1
    last_box_mismatch = eb[end] != b2
    cols = eachcol(car.pts)
    kept = Vector{Vector{Int}}()
    kept_idx = Int[]
    ndrop = 0
    for box in eb
        ind = searchsorted(cols, box)
        if isempty(ind)
            ndrop += 1
        else
            push!(kept, box); push!(kept_idx, ind[1])
        end
    end
    keep = [i == 1 || kept_idx[i] != kept_idx[i-1] for i in eachindex(kept_idx)]
    kept = kept[keep]
    nfix = 0
    for i in 1:length(kept)-1
        CS.chebyshev(kept[i], kept[i+1]) == 1 || (nfix += 1)
    end
    return (boxdist=boxdist, n_boxes=length(eb), n_dropped=ndrop, n_fix=nfix, n_kept=length(kept),
            sb_path=boxdist >= 2, scale_mismatch=(boxdist >= 2) && (first_box_mismatch || last_box_mismatch))
end

function edge_vector(cs, car, p, q, beta, prime, map::Symbol)
    # literal: the package's map_edge_to_cubes; corrected: positions divided by boxsize in the
    # branch of box distance >= 2 (cha_common.jl, edge_boxes_corrected)
    ch = map === :literal ? CS.map_edge_to_cubes(cs, p, q) : edge_chain(cs, p, q, :corrected)
    a = CS.annotate_chain(car, ch)
    v = zeros(Int, beta)
    for t in 1:beta
        v[t] = mod(Int(a[t]), prime)
    end
    return v
end

# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
function main(args)
    o = parse_cli(args, Dict(
        "positions" => "", "tangents" => "", "boxsize" => "", "sb-radius" => "1", "stride" => "1",
        "r-max" => "", "grid-heatmap" => "", "r-subdivisions" => "", "report-radii" => "",
        "starts" => "", "edges" => "", "stored-births" => "", "edge-max" => "",
        "ext-r-max" => "", "ext-subdivisions" => "61", "modes" => "curve,split,cloud",
        "field" => "2", "max-rank" => "", "package-check" => "0", "tri-samples" => "2000",
        "tri-radii" => "", "edge-maps" => "literal,corrected", "lengths" => "", "max-runs" => "", "seed" => "20261118",
        "out-dir" => "", "label" => "", "window" => ""))
    out = o["out-dir"]; isempty(out) && error("--out-dir is required")
    mkpath(out)
    T = Dict{String,Float64}()
    t0 = time()
    stride = parse(Int, o["stride"])
    boxsize = parse(Float64, o["boxsize"])
    sbr_f = parse(Float64, o["sb-radius"])
    sb_radius = isinteger(sbr_f) ? Int(sbr_f) : sbr_f
    r_max = parse(Float64, o["r-max"])
    prime = parse(Int, o["field"])
    CS.is_prime(prime) || error("--field must be a prime")
    modes = String.(split(o["modes"], ","))
    edge_maps = String.(split(o["edge-maps"], ","))
    all(in(("literal", "corrected")), edge_maps) || error("--edge-maps: literal and/or corrected")
    X, TX = load_lift(o["positions"], o["tangents"], stride)
    d, N = size(X)
    T["load"] = time() - t0

    t0 = time()
    ts = utb_trajectory_space_from_trajectory(X, TX, boxsize, sb_radius; flt_max_heuristic=r_max)
    cs = get_comparison_space(ts); car = CS.carrier(cs); metric = get_metric(ts)
    beta = betti_1(ts)
    M = get_trajectory(ts).trajectory
    T["build_trajectory_space"] = time() - t0
    println("N=$N d=$d stride=$stride C=$(metric.c) beta1(Y)=$beta boxes=$(size(car.pts, 2)) field=F_$prime")
    beta == 0 && @warn "beta1(Y) = 0: every rank is 0"
    max_rank = isempty(o["max-rank"]) ? max(beta, 1) : parse(Int, o["max-rank"])

    grid = !isempty(o["grid-heatmap"]) ? read_radius_grid(o["grid-heatmap"]) :
           collect(range(0.0, r_max; length=parse(Int, o["r-subdivisions"])))
    ext_grid = isempty(o["ext-r-max"]) ? Float64[] :
               collect(range(0.0, parse(Float64, o["ext-r-max"]); length=parse(Int, o["ext-subdivisions"])))
    report_radii = parse_floats(o["report-radii"])
    r_stop = maximum([grid; ext_grid; report_radii; r_max])
    edge_max = isempty(o["edge-max"]) ? r_stop : parse(Float64, o["edge-max"])
    edge_max >= r_stop || error("--edge-max must be >= every radius asked for ($r_stop)")

    ne = N - 1
    cls, sub = read_edge_classes(o["edges"], ne)
    if "split" in modes && isempty(o["edges"])
        error("mode split needs --edges")
    end

    # ---------------- windowed edge list ----------------
    lens_all, _ = read_segment_starts(o["starts"])
    W = isempty(o["window"]) ? maximum(lens_all) : parse(Int, o["window"])
    W >= maximum(lens_all) || error("--window $W is below the largest stored segment length $(maximum(lens_all))")
    println("window W = $W: only pairs with j - i <= $(W - 1) are listed")
    t0 = time()
    EI = Int32[]; EJ = Int32[]; EL = Float64[]
    for k in 1:ne
        push!(EI, k); push!(EJ, k + 1); push!(EL, metric(@view(M[:, k]), @view(M[:, k+1])))
    end
    for j in 1:N, i in max(1, j - W + 1):j-2
        dij = metric(@view(M[:, i]), @view(M[:, j]))
        if dij <= edge_max
            push!(EI, i); push!(EJ, j); push!(EL, dij)
        end
    end
    nE = length(EI)
    T["edge_list"] = time() - t0
    println("edges: $ne consecutive + $(nE - ne) other pairs with d_C <= $edge_max")

    t0 = time()
    maps = (:literal, :corrected)
    Amap = Dict(m => zeros(Int, beta, nE) for m in maps)
    mappedm = Dict(m => trues(nE) for m in maps)
    statsm = Dict(m => Vector{Any}(undef, nE) for m in maps)
    bndok = Dict(m => falses(nE) for m in maps)
    for e in 1:nE
        p = M[:, EI[e]]; q = M[:, EJ[e]]
        for m in maps
            if m === :corrected && statsm[:literal][e].boxdist <= 1
                # the two maps coincide when the endpoint boxes are equal or adjacent
                statsm[m][e] = statsm[:literal][e]; Amap[m][:, e] = Amap[:literal][:, e]
                mappedm[m][e] = mappedm[:literal][e]; bndok[m][e] = bndok[:literal][e]
                continue
            end
            statsm[m][e] = edge_stats(cs, car, p, q, d, boxsize, sb_radius, m)
            try
                ch = m === :literal ? CS.map_edge_to_cubes(cs, p, q) : edge_chain(cs, p, q, :corrected)
                bndok[m][e] = chain_has_endpoint_boundary(cs, car, p, q, ch)
                Amap[m][:, e] = edge_vector(cs, car, p, q, beta, prime, m)
            catch err
                mappedm[m][e] = false
            end
        end
        if e % 20000 == 0
            println("  mapped $e / $nE edges ($(round(time() - t0, digits=1)) s)")
            flush(stdout)
        end
    end
    T["edge_mapping"] = time() - t0
    n_unmapped = Dict(string(m) => count(!, mappedm[m]) for m in maps)
    for m in maps
        n_unmapped[string(m)] > 0 && @warn "$(n_unmapped[string(m)]) edges could not be mapped with the $m edge map (error); they are left out"
    end
    n_annot_differs = count(e -> Amap[:literal][:, e] != Amap[:corrected][:, e], 1:nE)
    println("edges whose annotation differs between the literal and the corrected map: $n_annot_differs of $nE")

    # consecutive edge table
    open(joinpath(out, "consecutive_edge_vectors.csv"), "w") do io
        println(io, "edge_index,class,subclass,d_C,boxdist,annotation_literal,annotation_corrected,boundary_ok_literal,boundary_ok_corrected,n_boxes_literal,n_dropped_literal,n_fix_literal,n_dropped_corrected,n_fix_corrected,sb_branch,mapped_literal,mapped_corrected")
        for k in 1:ne
            sl = statsm[:literal][k]; sc = statsm[:corrected][k]
            println(io, "$k,$(cls[k]),$(sub[k]),$(EL[k]),$(sl.boxdist),$(join(Amap[:literal][:, k], ";")),$(join(Amap[:corrected][:, k], ";")),$(bndok[:literal][k]),$(bndok[:corrected][k]),$(sl.n_boxes),$(sl.n_dropped),$(sl.n_fix),$(sc.n_dropped),$(sc.n_fix),$(sl.sb_path),$(mappedm[:literal][k]),$(mappedm[:corrected][k])")
        end
    end

    # ---------------- (iii) repair statistics ----------------
    bins = sort(unique(filter(x -> x > 0, [report_radii; r_max; boxsize; edge_max])))
    groups = Dict{String,Vector{Int}}()
    for k in 1:ne
        push!(get!(groups, "consecutive_" * cls[k], Int[]), k)
        isempty(sub[k]) || push!(get!(groups, "consecutive_" * sub[k], Int[]), k)
    end
    for e in ne+1:nE
        b = findfirst(x -> EL[e] <= x, bins)
        lo = b == 1 ? 0.0 : bins[b-1]
        push!(get!(groups, "nonconsecutive_len_gt_$(lo)_le_$(bins[b])", Int[]), e)
    end
    for r in report_radii
        push!(get!(groups, "all_len_le_$(r)", Int[]), filter(e -> EL[e] <= r, 1:nE)...)
    end
    repair = Dict{String,Any}()
    open(joinpath(out, "repair_stats.csv"), "w") do io
        println(io, "group,map,n_edges,frac_sb_branch,n_sb_branch,frac_with_dropped_box,mean_dropped,frac_with_fix_edge,mean_fix_edge,frac_boundary_equals_endpoints,frac_unmapped,frac_nonzero_annotation,frac_annotation_differs_between_maps")
        for g in sort(collect(keys(groups))), m in maps
            idx = groups[g]; n = length(idx)
            n == 0 && continue
            st = statsm[m]; A = Amap[m]
            nsb = count(e -> st[e].sb_path, idx)
            fd = count(e -> st[e].n_dropped > 0, idx) / n
            md = sum(e -> st[e].n_dropped, idx) / n
            ff = count(e -> st[e].n_fix > 0, idx) / n
            mf = sum(e -> st[e].n_fix, idx) / n
            fb = count(e -> bndok[m][e], idx) / n
            fu = count(e -> !mappedm[m][e], idx) / n
            fnz = count(e -> mappedm[m][e] && any(!=(0), A[:, e]), idx) / n
            fdiff = count(e -> Amap[:literal][:, e] != Amap[:corrected][:, e], idx) / n
            println(io, "$g,$m,$n,$(nsb / n),$nsb,$fd,$md,$ff,$mf,$fb,$fu,$fnz,$fdiff")
            repair["$(g)|$(m)"] = Dict("n_edges" => n, "frac_sb_branch" => nsb / n, "n_sb_branch" => nsb,
                "frac_with_dropped_box" => fd, "mean_dropped" => md,
                "frac_with_fix_edge" => ff, "mean_fix_edge" => mf, "frac_boundary_equals_endpoints" => fb,
                "frac_unmapped" => fu, "frac_nonzero_annotation" => fnz, "frac_annotation_differs_between_maps" => fdiff)
        end
    end

    # ---------------- (ii) triangle consistency ----------------
    t0 = time()
    rng = MersenneTwister(parse(Int, o["seed"]))
    tri_radii = isempty(o["tri-radii"]) ? sort(unique(filter(x -> x > 0, [report_radii; r_max; edge_max]))) : parse_floats(o["tri-radii"])
    tri_radii = filter(r -> r <= edge_max, tri_radii)
    ntri = parse(Int, o["tri-samples"])
    eidx = Dict{Tuple{Int,Int},Int}()
    for e in 1:nE
        eidx[(Int(EI[e]), Int(EJ[e]))] = e
    end
    tri_rows = Any[]
    function tri_eval(tris, io, kind, r)
        for m in maps
            nz = 0; ns = 0; nskip = 0
            for (a, b, c) in tris
                eab = get(eidx, (a, b), 0); ebc = get(eidx, (b, c), 0); eac = get(eidx, (a, c), 0)
                if eab == 0 || ebc == 0 || eac == 0 || !mappedm[m][eab] || !mappedm[m][ebc] || !mappedm[m][eac]
                    nskip += 1; continue
                end
                ns += 1
                A = Amap[m]
                any(t -> mod(A[t, ebc] - A[t, eac] + A[t, eab], prime) != 0, 1:beta) && (nz += 1)
            end
            println(io, "$kind,$m,$r,$(r / boxsize),$ns,$nz,$(ns == 0 ? NaN : nz / ns),$nskip")
            push!(tri_rows, Dict("kind" => kind, "map" => string(m), "radius" => r, "n" => ns, "n_nonzero" => nz))
        end
    end
    open(joinpath(out, "triangles.csv"), "w") do io
        println(io, "kind,map,radius,radius_over_boxsize,n_sampled,n_nonzero_boundary,frac_nonzero,n_skipped")
        for r in tri_radii
            # random triangles of diameter <= r (all three edges <= r)
            tris = NTuple{3,Int}[]; attempts = 0
            while length(tris) < ntri && attempts < 50 * ntri
                attempts += 1
                i = rand(rng, 1:N)
                nb = [j for j in max(1, i - W + 1):min(N, i + W - 1) if j != i && metric(@view(M[:, i]), @view(M[:, j])) <= r]
                length(nb) < 2 && continue
                j, k = nb[randperm(rng, length(nb))[1:2]]
                metric(@view(M[:, j]), @view(M[:, k])) <= r || continue
                a, b, c = sort([i, j, k])
                push!(tris, (a, b, c))
            end
            tri_eval(tris, io, "diameter_le_r", r)
            # triangles used by the package's component adjacency: (i, j, j+1) and (i, i+1, j)
            # with both non-consecutive edges <= r, the consecutive edge of any length
            long = [e for e in ne+1:nE if EL[e] <= r]
            tris = NTuple{3,Int}[]
            if !isempty(long)
                for t in 1:ntri
                    e = long[rand(rng, 1:length(long))]
                    i = Int(EI[e]); j = Int(EJ[e])
                    if rand(rng, Bool)
                        j + 1 <= N || continue
                        metric(@view(M[:, i]), @view(M[:, j+1])) <= r || continue
                        push!(tris, (i, j, j + 1))
                    else
                        i + 1 < j || continue
                        metric(@view(M[:, i+1]), @view(M[:, j])) <= r || continue
                        push!(tris, (i, i + 1, j))
                    end
                end
            end
            tri_eval(tris, io, "package_adjacency", r)
        end
    end
    T["triangles"] = time() - t0

    # ---------------- segments ----------------
    lens, starts = read_segment_starts(o["starts"])
    if !isempty(o["lengths"])
        keepL = Set(parse.(Int, split(o["lengths"], ",")))
        lens = filter(in(keepL), lens)
    end
    maxruns = isempty(o["max-runs"]) ? typemax(Int) : parse(Int, o["max-runs"])

    filt_of(mode, e) = begin
        if e <= ne
            if mode == "curve"
                0.0
            elseif mode == "split"
                (cls[e] == "flow" || cls[e] == "cylinder") ? 0.0 : EL[e]
            else
                EL[e]
            end
        else
            EL[e]
        end
    end

    U = DSU(N, beta)
    pv1 = zeros(Int, beta); pv2 = zeros(Int, beta); stack = Int[]; c = zeros(Int, beta)
    births = Dict{String,Dict{Tuple{Int,Int},Vector{Float64}}}()
    ncomp = Dict{String,Dict{Tuple{Int,Int},Vector{Int}}}()
    rr = sort(report_radii)
    variants = String[]
    for mode in modes, mp in edge_maps
        push!(variants, "$(mode)_$(mp)")
    end
    for vname in variants
        mode, mpname = String.(split(vname, "_"))
        A = Amap[Symbol(mpname)]; mapped = mappedm[Symbol(mpname)]
        t0 = time()
        F = [filt_of(mode, e) for e in 1:nE]
        perm = sortperm(F)   # stable: ties keep the order of the edge list
        # the same order, materialized once for sequential access
        Fp = F[perm]; Ip = EI[perm]; Jp = EJ[perm]; Mp = mapped[perm]
        bd = Dict{Tuple{Int,Int},Vector{Float64}}()
        nc = Dict{Tuple{Int,Int},Vector{Int}}()
        for L in lens
            st = starts[L]
            for (run, s) in enumerate(st)
                run > maxruns && break
                a = s; b = s + L - 1
                reset!(U, a, b)
                B = Basis(); bl = Float64[]
                comps = L
                rec = fill(-1, length(rr)); ri = 1
                for k in 1:nE
                    f = Fp[k]
                    f > r_stop && break
                    while ri <= length(rr) && f > rr[ri]
                        rec[ri] = comps; ri += 1
                    end
                    i = Int(Ip[k]); j = Int(Jp[k])
                    (i >= a && j <= b) || continue
                    Mp[k] || continue
                    e = perm[k]
                    r1 = find!(U, i, pv1, prime, stack)
                    r2 = find!(U, j, pv2, prime, stack)
                    if r1 != r2
                        if U.size[r1] >= U.size[r2]
                            for t in 1:beta; U.off[t, r2] = mod(pv1[t] + A[t, e] - pv2[t], prime); end
                            U.parent[r2] = r1; U.size[r1] += U.size[r2]
                        else
                            for t in 1:beta; U.off[t, r1] = mod(pv2[t] - A[t, e] - pv1[t], prime); end
                            U.parent[r1] = r2; U.size[r2] += U.size[r1]
                        end
                        comps -= 1
                    elseif length(B.vecs) < beta
                        for t in 1:beta; c[t] = mod(pv1[t] + A[t, e] - pv2[t], prime); end
                        add_if_independent!(B, c, prime) && push!(bl, f)
                    end
                    if length(B.vecs) == beta && comps == 1
                        break
                    end
                end
                while ri <= length(rr)
                    rec[ri] = comps; ri += 1
                end
                bd[(L, run)] = bl
                nc[(L, run)] = rec
            end
        end
        births[vname] = bd; ncomp[vname] = nc
        T["segments_" * vname] = time() - t0
        println("mode $mode, $mpname edge map: $(length(bd)) segments in $(round(T["segments_" * vname], digits=1)) s")
        flush(stdout)

        open(joinpath(out, "births_$(vname).csv"), "w") do io
            println(io, "segment_length,run_index,start_index,rank_at_r_stop,births," * join(["n_components_r$(r)" for r in rr], ","))
            for L in lens, (run, s) in enumerate(starts[L])
                haskey(bd, (L, run)) || continue
                println(io, "$L,$run,$s,$(length(bd[(L, run)])),\"$(join(bd[(L, run)], ";"))\"," * join(nc[(L, run)], ","))
            end
        end
        for (gname, g) in (("grid", grid), ("ext", ext_grid))
            isempty(g) && continue
            for k in 0:max_rank
                open(joinpath(out, "rank_heatmap_$(vname)_$(gname)_rank$(k).csv"), "w") do io
                    println(io, "radius," * join(lens, ","))
                    for r in g
                        cnt = [count(run -> haskey(bd, (L, run)) && count(<=(r), bd[(L, run)]) == k, 1:length(starts[L])) for L in lens]
                        println(io, "$r," * join(cnt, ","))
                    end
                end
            end
        end
        open(joinpath(out, "rank_at_radius_$(vname).csv"), "w") do io
            println(io, "radius,segment_length,n_segments," * join(["rank$(k)" for k in 0:max_rank], ",") * ",mean_n_components")
            for r in rr, L in lens
                keys_L = [(L, run) for run in 1:length(starts[L]) if haskey(bd, (L, run))]
                cnt = [count(kk -> count(<=(r), bd[kk]) == k, keys_L) for k in 0:max_rank]
                ri = findfirst(==(r), rr)
                mc = sum(kk -> nc[kk][ri], keys_L) / length(keys_L)
                println(io, "$r,$L,$(length(keys_L))," * join(cnt, ",") * ",$mc")
            end
        end
    end

    # ---------------- validation against the stored run and the package ----------------
    validation = Dict{String,Any}()
    if haskey(births, "curve_literal") && !isempty(o["stored-births"])
        stored = read_birth_summary(o["stored-births"])
        bd = births["curve_literal"]
        n_eq = 0; n_tot = 0; n_more = 0; n_fewer = 0; n_valdiff = 0; examples = Any[]
        for (key, bl) in bd
            haskey(stored, key) || continue
            mine = filter(<=(r_max), bl)
            st = stored[key]
            n_tot += 1
            if length(mine) == length(st) && all(isapprox.(mine, st; atol=1e-12, rtol=1e-9))
                n_eq += 1
            else
                length(mine) > length(st) ? (n_more += 1) : length(mine) < length(st) ? (n_fewer += 1) : (n_valdiff += 1)
                length(examples) < 20 && push!(examples, Dict("length" => key[1], "run" => key[2], "curve_mode" => mine, "stored" => st))
            end
        end
        # heatmap comparison on the stored grid, rank at the grid radii
        hm_mismatch = 0; hm_cells = 0
        for r in grid, L in lens
            keys_L = [(L, run) for run in 1:length(starts[L]) if haskey(bd, (L, run)) && haskey(stored, (L, run))]
            mine = [count(<=(r), bd[kk]) for kk in keys_L]
            st = [count(<=(r), stored[kk]) for kk in keys_L]
            hm_cells += 1
            sort(mine) == sort(st) || (hm_mismatch += 1)
        end
        validation["curve_vs_stored_births"] = Dict("n_segments" => n_tot, "n_identical_births" => n_eq,
            "n_curve_more_bars" => n_more, "n_curve_fewer_bars" => n_fewer, "n_same_count_other_values" => n_valdiff,
            "examples" => examples,
            "heatmap_cells_compared" => hm_cells, "heatmap_cells_with_different_rank_counts" => hm_mismatch,
            "note" => "heatmap cells here are rank counts recomputed from the stored births; the stored heatmap files themselves are compared under curve_vs_stored_heatmap_files")
        println("validation curve vs stored: $n_eq / $n_tot identical; more bars $n_more, fewer $n_fewer, other $n_valdiff; heatmap cells (from the stored births) differing $hm_mismatch / $hm_cells")
    end
    # the stored heatmap files themselves (<prefix>_rank_heatmap_rank<k>.csv), cell by cell, against the
    # curve_literal heatmaps on the stored grid; only meaningful when every stored segment was evaluated
    if haskey(births, "curve_literal") && !isempty(o["grid-heatmap"]) && occursin("rank0.csv", o["grid-heatmap"]) &&
       isempty(o["lengths"]) && isempty(o["max-runs"])
        bd = births["curve_literal"]
        files_cmp = Dict{String,Any}()
        for k in 0:max_rank
            f = replace(o["grid-heatmap"], "rank0.csv" => "rank$(k).csv")
            isfile(f) || continue
            S = readdlm(f, ',', Float64; skipstart=1)
            hdr = parse.(Int, split(readline(f), ",")[2:end])
            ncell = 0; ndiff = 0
            for (ri, r) in enumerate(S[:, 1]), (ci, L) in enumerate(hdr)
                haskey(starts, L) || continue
                mine = count(run -> haskey(bd, (L, run)) && count(<=(r), bd[(L, run)]) == k, 1:length(starts[L]))
                ncell += 1
                mine == Int(S[ri, ci+1]) || (ndiff += 1)
            end
            files_cmp["rank$(k)"] = Dict("file" => f, "cells_compared" => ncell, "cells_differing" => ndiff)
            println("validation curve_literal vs stored heatmap file rank $k: $ndiff of $ncell cells differ")
        end
        validation["curve_vs_stored_heatmap_files"] = files_cmp
    end
    npc = parse(Int, o["package-check"])
    if npc > 0
        t0 = time()
        stored = isempty(o["stored-births"]) ? Dict{Tuple{Int,Int},Vector{Float64}}() : read_birth_summary(o["stored-births"])
        keys_all = [(L, run) for L in lens for run in 1:min(length(starts[L]), maxruns)]
        pick = keys_all[randperm(rng, length(keys_all))[1:min(npc, length(keys_all))]]
        rows = Any[]
        n_pkg_eq_stored = 0; n_pkg_eq_curve = 0
        for (L, run) in pick
            s = starts[L][run]
            sig = cycling_signature(ts, s:(s+L-1), r_max; field=CS.FF{prime})
            pb = Float64.(sig.birth_vector)
            st = get(stored, (L, run), nothing)
            cu = haskey(births, "curve_literal") ? filter(<=(r_max), births["curve_literal"][(L, run)]) : nothing
            eqs = st === nothing ? nothing : (length(pb) == length(st) && all(isapprox.(pb, st; atol=1e-12, rtol=1e-9)))
            eqc = cu === nothing ? nothing : (length(pb) == length(cu) && all(isapprox.(pb, cu; atol=1e-12, rtol=1e-9)))
            eqs === true && (n_pkg_eq_stored += 1)
            eqc === true && (n_pkg_eq_curve += 1)
            push!(rows, Dict("length" => L, "run" => run, "start" => s, "package" => pb, "stored" => st, "curve_mode" => cu,
                "package_equals_stored" => eqs, "package_equals_curve_mode" => eqc))
        end
        validation["package_direct"] = Dict("n_checked" => length(pick), "n_package_equals_stored" => n_pkg_eq_stored,
            "n_package_equals_curve_mode" => n_pkg_eq_curve, "rows" => rows)
        T["package_check"] = time() - t0
        println("package direct check: $(length(pick)) segments; equals stored $n_pkg_eq_stored; equals curve mode $n_pkg_eq_curve")
    end

    # ---------------- summary ----------------
    rank_summary = Dict{String,Any}()
    for vname in variants, r in rr
        bd = births[vname]
        rank_summary["$(vname)_r$(r)"] = Dict(string(L) => [count(run -> haskey(bd, (L, run)) && count(<=(r), bd[(L, run)]) == k, 1:length(starts[L])) for k in 0:max_rank] for L in lens)
    end
    summary = Dict("label" => o["label"], "positions" => o["positions"], "tangents" => o["tangents"],
        "window" => W, "variant" => "E5_signature_modes_window.jl: pairs with j - i <= window - 1 only",
        "boxsize" => boxsize, "sb_radius" => sb_radius, "C" => metric.c, "stride" => stride, "r_max" => r_max,
        "field" => prime, "beta1_Y" => beta, "n_boxes_Y" => size(car.pts, 2), "n_samples" => N,
        "n_edges_consecutive" => ne, "n_edges_other" => nE - ne, "edge_max" => edge_max, "n_unmapped_edges" => n_unmapped,
        "modes" => modes, "edge_maps" => edge_maps, "variants" => variants,
        "n_edges_annotation_differs_between_maps" => n_annot_differs, "report_radii" => rr, "grid_max" => maximum(grid), "ext_grid_max" => isempty(ext_grid) ? nothing : maximum(ext_grid),
        "rank_counts_at_report_radii_by_length(rank0..max_rank)" => rank_summary,
        "repair_stats" => repair, "triangles" => tri_rows, "validation" => validation, "timings_s" => T,
        "scale_convention" => "an edge enters at its length d_C; rank at r = #births <= r")
    write_json(joinpath(out, "modes_summary.json"), summary)
    println("timings: ", T)
end

main(ARGS)
