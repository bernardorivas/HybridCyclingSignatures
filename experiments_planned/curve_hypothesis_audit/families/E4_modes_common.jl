# Shared code of the E4 curve hypothesis audit (full-loop and subsegment drivers).
#
# The E4 signature runs (period_family_common_tube/cycling_rank_common_tube.jl and subsegment_rank_common_tube.jl) do not use utb_trajectory_space_from_trajectory: the comparison space is the cover of the union of several lifts (period-1 lift, daughter lift, and for the subsegments the tiled lift), and the metric is DynamicDistance(d, C) with C given on the command line, not boxsize * sb_radius. T3 (signature_modes.jl) builds Y from the run's own samples with C = boxsize * sb_radius, so it cannot be used unchanged for E4. This file reimplements T3's three modes for the E4 comparison spaces, with the package used read-only:
#   - Y is built by sb_cubical_vr_comparison_space_via_cover exactly as the E4 drivers build it;
#   - every edge (p_i, p_j), i < j, is annotated by annotate_chain(carrier, map_edge_to_cubes(Y, p_i, p_j)) (the package's literal edge map), kept as an integer vector; for endpoint boxes at Chebyshev distance >= 2 the corrected map of cha_common.jl is also evaluated;
#   - modes: curve (every consecutive edge enters at 0, the package's cycles), split (a consecutive edge enters at 0 only if its class is flow or cylinder), cloud (every edge enters at its length);
#   - for each field F_p, union-find with vector potentials mod p over the edges sorted by filtration value gives the births (rank at r = number of births <= r, as CyclingSignatures.dimension); when beta_1(Y) = 1 an integer pass gives the greatest common divisor of the integer classes of the cycles of the graph at each threshold.
# Scale convention as in the package: an edge enters at its length d_C, and the rank at r counts the births <= r.

include(joinpath(@__DIR__, "..", "cha_common.jl"))
using SparseArrays

# Quantization of sb_cubical_vr_comparison_space_via_cover, as in cycling_rank_common_tube.jl.
function e4_quantize(M, boxsize, sb_radius)
    d = div(size(M, 1), 2)
    Q = Matrix{Int}(undef, size(M))
    Q[1:d, :] = round.(Int, M[1:d, :] ./ boxsize)
    Q[d+1:2d, :] = mapslices(v -> round.(Int, normalize(v, Inf) * sb_radius), M[d+1:2d, :], dims=1)
    return Q
end

"""Y as cycling_rank_common_tube.jl builds it: the cover of the period-1 lift, replaced by the cover of the union when the daughter is not fully covered."""
function e4_full_loop_space(gamma, daughter, b, sb_radius)
    Y1 = sb_cubical_vr_comparison_space_via_cover(gamma, b, sb_radius)
    daughter === nothing && return Y1, Dict("covered" => nothing, "union" => false)
    boxes1 = Set(eachcol(CS.carrier(Y1).pts))
    QA = e4_quantize(daughter, b, sb_radius)
    covered = count(col -> col in boxes1, eachcol(QA))
    if covered < size(QA, 2)
        return sb_cubical_vr_comparison_space_via_cover(hcat(gamma, daughter), b, sb_radius), Dict("covered" => covered, "union" => true)
    end
    return Y1, Dict("covered" => covered, "union" => false)
end

load_unit_lift(base) = (XT = load_lift(base * "_positions.csv", base * "_tangents.csv", 1); [XT[1]; XT[2]])

function read_tags_kinds(path)
    kinds = String[]
    for ln in readlines(path)[2:end]
        isempty(strip(ln)) && continue
        push!(kinds, String(split(ln, ",")[2]))
    end
    return kinds
end

"""Edge list: the consecutive pairs (k, k+1) of every segment range given (all of them, whatever their length), then every other pair i < j - 1 inside one of the ranges with d_C <= emax. Pairs are deduplicated across overlapping ranges by taking the union of the ranges [lo, hi] = [min start, max end] (the ranges of one trajectory)."""
function e4_edges(M, metric, emax, lo, hi)
    d = div(size(M, 1), 2)
    EI = Int32[]; EJ = Int32[]; EL = Float64[]
    for k in lo:hi-1
        push!(EI, k); push!(EJ, k + 1); push!(EL, metric(@view(M[:, k]), @view(M[:, k+1])))
    end
    ne = length(EI)
    e2 = emax^2
    @inbounds for j in lo:hi, i in lo:j-2
        s = 0.0
        for t in 1:d
            s += (M[t, i] - M[t, j])^2
            s > e2 && break
        end
        s > e2 && continue
        dij = metric(@view(M[:, i]), @view(M[:, j]))
        if dij <= emax
            push!(EI, i); push!(EJ, j); push!(EL, dij)
        end
    end
    return EI, EJ, EL, ne
end

"""Integer annotations of the edges under the literal map (the package's map_edge_to_cubes) and, where the endpoint boxes are at Chebyshev distance >= 2, under the corrected map; box distances; repair counts (boxes dropped, fix_edge gaps) for the edges in that branch, the only ones where boxes can be missing from Y or non-adjacent (for box distance <= 1 the package returns the two endpoint boxes, which lie in Y because Y contains the box of every sample of the trajectory)."""
function e4_map_edges(cs, M, EI, EJ, beta)
    car = CS.carrier(cs)
    nE = length(EI)
    A = zeros(Int16, beta, nE)
    boxdist = zeros(Int8, nE)
    corrected = Dict{Int,Vector{Int}}()
    nfail = 0
    cols = eachcol(car.pts)
    rep = Dict("n_sb_branch" => 0, "n_sb_with_dropped_box" => 0, "n_sb_with_fix_gap" => 0, "n_sb_zero_chain_literal" => 0,
        "n_sb_annotation_differs" => 0, "n_endpoint_box_missing" => 0)
    for e in 1:nE
        p = @view M[:, EI[e]]; q = @view M[:, EJ[e]]
        b1 = sb_box(cs, p); b2 = sb_box(cs, q)
        bd = maximum(abs.(b1 .- b2))
        boxdist[e] = min(bd, 127)
        (isempty(searchsorted(cols, b1)) || isempty(searchsorted(cols, b2))) && (rep["n_endpoint_box_missing"] += 1)
        local a
        try
            a = CS.annotate_chain(car, CS.map_edge_to_cubes(cs, p, q))
        catch err
            nfail += 1
            continue
        end
        for t in 1:beta
            v = Int(a[t]); abs(v) > typemax(Int16) && error("annotation out of Int16 range")
            A[t, e] = v
        end
        if bd >= 2
            rep["n_sb_branch"] += 1
            eb = edge_boxes_literal(cs, collect(p), collect(q))
            kept = [box for box in eb if !isempty(searchsorted(cols, box))]
            length(kept) < length(eb) && (rep["n_sb_with_dropped_box"] += 1)
            any(i -> CS.chebyshev(kept[i], kept[i+1]) > 1, 1:max(length(kept) - 1, 0)) && (rep["n_sb_with_fix_gap"] += 1)
            ch = CS.map_edge_to_cubes(cs, p, q)
            count(!iszero, ch.nzval) == 0 && (rep["n_sb_zero_chain_literal"] += 1)
            ac = CS.annotate_chain(car, edge_chain(cs, collect(p), collect(q), :corrected))
            corrected[e] = [Int(ac[t]) for t in 1:beta]
            corrected[e] != [Int(A[t, e]) for t in 1:beta] && (rep["n_sb_annotation_differs"] += 1)
        end
    end
    rep["n_mapping_errors"] = nfail
    return A, boxdist, corrected, rep
end

"""Filtration value of edge e in a mode."""
function e4_filtration(mode, EL, ne, cls)
    F = copy(EL)
    if mode == "curve"
        F[1:ne] .= 0.0
    elseif mode == "split"
        for k in 1:ne
            (cls[k] == "flow" || cls[k] == "cylinder") && (F[k] = 0.0)
        end
    elseif mode != "cloud"
        error("unknown mode $mode")
    end
    return F
end

# union-find with potentials in (Z/p)^beta (p = 0: integers, beta must be 1)
mutable struct E4DSU
    parent::Vector{Int}
    sz::Vector{Int}
    off::Matrix{Int}
end
E4DSU(n, beta) = E4DSU(collect(1:n), ones(Int, n), zeros(Int, beta, n))

red(x, p) = p == 0 ? x : mod(x, p)

function e4_find!(U::E4DSU, v, pv, p, stack)
    empty!(stack)
    x = v
    while U.parent[x] != x
        push!(stack, x); x = U.parent[x]
    end
    root = x
    for idx in length(stack):-1:1
        y = stack[idx]; par = U.parent[y]
        if par != root
            @inbounds for t in axes(U.off, 1)
                U.off[t, y] = red(U.off[t, y] + U.off[t, par], p)
            end
            U.parent[y] = root
        end
    end
    fill!(pv, 0)
    if v != root
        @inbounds for t in axes(U.off, 1); pv[t] = U.off[t, v]; end
    end
    return root
end

"""Reduce c against the echelon basis B (mod p); add it if independent. Returns true when added."""
function e4_add_independent!(B, piv, c, p)
    for (b, q) in zip(B, piv)
        f = c[q]
        if f != 0
            @inbounds for t in eachindex(c); c[t] = mod(c[t] - f * b[t], p); end
        end
    end
    q = findfirst(!=(0), c)
    q === nothing && return false
    inv = invmod(c[q], p)
    for t in eachindex(c); c[t] = mod(c[t] * inv, p); end
    push!(B, copy(c)); push!(piv, q)
    return true
end

"""One pass over the edges of the vertex range lo:hi in filtration order, up to the value rstop.
p > 0: births of independent cycle vectors mod p (with the raw vector of each new cycle).
p = 0 (beta = 1 only): integer cycle values; records each change of the greatest common divisor.
Also returns the number of components just after all edges with value <= r, for each r in comp_radii (sorted)."""
function e4_pass(F, perm, EI, EJ, A, corr, use_corr, beta, p, lo, hi, rstop, comp_radii, U, stack)
    @inbounds for v in lo:hi
        U.parent[v] = v; U.sz[v] = 1
        for t in axes(U.off, 1); U.off[t, v] = 0; end
    end
    pv1 = zeros(Int, beta); pv2 = zeros(Int, beta); c = zeros(Int, beta); a = zeros(Int, beta)
    B = Vector{Vector{Int}}(); piv = Int[]
    births = Float64[]; vecs = Vector{Vector{Int}}()
    g = 0; events = Any[]
    comps = hi - lo + 1
    rec = fill(-1, length(comp_radii)); ri = 1
    for e in perm
        f = F[e]
        f > rstop && break
        while ri <= length(comp_radii) && f > comp_radii[ri]
            rec[ri] = comps; ri += 1
        end
        i = Int(EI[e]); j = Int(EJ[e])
        (i >= lo && j <= hi) || continue
        if use_corr && haskey(corr, e)
            for t in 1:beta; a[t] = red(corr[e][t], p); end
        else
            for t in 1:beta; a[t] = red(Int(A[t, e]), p); end
        end
        r1 = e4_find!(U, i, pv1, p, stack)
        r2 = e4_find!(U, j, pv2, p, stack)
        if r1 != r2
            if U.sz[r1] >= U.sz[r2]
                for t in 1:beta; U.off[t, r2] = red(pv1[t] + a[t] - pv2[t], p); end
                U.parent[r2] = r1; U.sz[r1] += U.sz[r2]
            else
                for t in 1:beta; U.off[t, r1] = red(pv2[t] - a[t] - pv1[t], p); end
                U.parent[r1] = r2; U.sz[r2] += U.sz[r1]
            end
            comps -= 1
        else
            for t in 1:beta; c[t] = red(pv1[t] + a[t] - pv2[t], p); end
            if p == 0
                v = c[1]
                if v != 0
                    g2 = gcd(g, v)
                    if g2 != g
                        # package orientation: curve_cycle(i, j) has the path with +1 and (i, j) with -1, so its value is -v
                        push!(events, (f, g2, i, j, -v)); g = g2
                    end
                end
            elseif length(B) < beta
                raw = copy(c)
                if e4_add_independent!(B, piv, c, p)
                    push!(births, f); push!(vecs, raw)
                end
            end
        end
    end
    while ri <= length(comp_radii)
        rec[ri] = comps; ri += 1
    end
    return births, vecs, events, rec
end

# small CSV helpers
csvq(s) = "\"" * replace(string(s), "\"" => "\"\"") * "\""
splitcsv(ln) = begin
    out = String[]; cur = IOBuffer(); inq = false
    for ch in ln
        if ch == '"'
            inq = !inq
        elseif ch == ',' && !inq
            push!(out, String(take!(cur)))
        else
            write(cur, ch)
        end
    end
    push!(out, String(take!(cur)))
    out
end
parse_births(s) = isempty(strip(s)) ? Float64[] : parse.(Float64, split(s, ";"))
