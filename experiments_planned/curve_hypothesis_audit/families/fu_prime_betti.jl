#!/usr/bin/env julia
#
# Follow-up odd_prime (2026-11-18). beta_1 of the comparison space Y over several prime fields, and a check
# that the package's integer cohomology basis h1 annotates H_1(Y over F_p) faithfully.
#
# The package's betti_1(Y) is size(h1, 1), the number of rows of an integer cohomology basis (CubicalVRCarrier,
# H1Cohomology/H1.jl: integer row reductions, no field). It is therefore not a mod-p quantity. Here Y is built
# exactly as signature_modes.jl builds it (utb_trajectory_space_from_trajectory after the stride), and for every
# prime p in --fields:
#   dim Z_1       = E - (V - c)            (V boxes, E edges of the nerve, c components, so the rank of d_1 is V - c)
#   rank_p(d_2)   by sparse column reduction of the triangle boundaries mod p
#   beta_1(Y over F_p) = dim Z_1 - rank_p(d_2)
#   ann_rank_p    = rank over F_p of (h1 mod p) on the fundamental cycles of a spanning forest of the nerve, which
#                   is the rank of the annotation map H_1(Y over F_p) -> F_p^beta that signature_modes.jl uses
# The annotation is faithful for F_p when ann_rank_p == beta_1(Y over F_p). The cocycle property h1 * d_2 = 0 over Z is
# checked once. 1000003 is included as a proxy for the rational Betti number.
#
# julia --project=<code>/period_doubling/julia fu_prime_betti.jl --positions P --tangents T --boxsize 0.3 \
#   --sb-radius 1 [--stride 1] --r-max 0.3 [--fields 2,3,43,1000003] --out file.json

include(joinpath(@__DIR__, "..", "cha_common.jl"))
using SparseArrays

"""Rank mod p of the sparse columns (vectors of (row, value) sorted by row), by column reduction."""
function rank_mod_p(cols::Vector{Vector{Tuple{Int,Int}}}, p::Int)
    pivot_col = Dict{Int,Int}()   # lowest row => index into reduced
    reduced = Vector{Dict{Int,Int}}()
    rk = 0
    for col in cols
        c = Dict{Int,Int}()
        for (r, v) in col
            vv = mod(get(c, r, 0) + v, p)
            vv == 0 ? delete!(c, r) : (c[r] = vv)
        end
        while !isempty(c)
            low = maximum(keys(c))
            j = get(pivot_col, low, 0)
            if j == 0
                # normalize so the pivot entry is 1
                inv = invmod(c[low], p)
                for k in keys(c)
                    c[k] = mod(c[k] * inv, p)
                end
                push!(reduced, c)
                pivot_col[low] = length(reduced)
                rk += 1
                break
            else
                b = reduced[j]
                f = c[low]
                for (k, v) in b
                    nv = mod(get(c, k, 0) - f * v, p)
                    nv == 0 ? delete!(c, k) : (c[k] = nv)
                end
            end
        end
    end
    return rk
end

"""Rank mod p of a small dense integer matrix."""
function dense_rank_mod_p(A::Matrix{Int}, p::Int)
    M = mod.(A, p)
    m, n = size(M)
    rk = 0
    for j in 1:n
        rk == m && break
        piv = 0
        for i in rk+1:m
            if M[i, j] != 0
                piv = i; break
            end
        end
        piv == 0 && continue
        rk += 1
        M[[rk, piv], :] = M[[piv, rk], :]
        inv = invmod(M[rk, j], p)
        M[rk, :] = mod.(M[rk, :] .* inv, p)
        for i in 1:m
            if i != rk && M[i, j] != 0
                M[i, :] = mod.(M[i, :] .- M[i, j] .* M[rk, :], p)
            end
        end
    end
    return rk
end

function main(args)
    o = parse_cli(args, Dict("positions" => "", "tangents" => "", "boxsize" => "", "sb-radius" => "1", "stride" => "1",
        "r-max" => "", "fields" => "2,3,43,1000003", "out" => "", "label" => ""))
    isempty(o["out"]) && error("--out is required")
    stride = parse(Int, o["stride"])
    boxsize = parse(Float64, o["boxsize"])
    sbr_f = parse(Float64, o["sb-radius"])
    sb_radius = isinteger(sbr_f) ? Int(sbr_f) : sbr_f
    r_max = parse(Float64, o["r-max"])
    fields = parse.(Int, split(o["fields"], ","))
    X, TX = load_lift(o["positions"], o["tangents"], stride)
    ts = utb_trajectory_space_from_trajectory(X, TX, boxsize, sb_radius; flt_max_heuristic=r_max)
    cs = get_comparison_space(ts); car = CS.carrier(cs)
    h1 = car.h1
    beta_pkg = betti_1(ts)
    V = size(car.pts, 2)
    E1 = car.cplx.cells[1]; E2 = car.cplx.cells[2]
    E = length(E1); T = length(E2)
    println("V=$V E=$E T=$T beta_package(size h1)=$beta_pkg h1 type $(typeof(h1)) size $(size(h1))")
    eidx = Dict{Vector{Int},Int}(s.vertices => k for (k, s) in enumerate(E1))
    length(eidx) == E || error("duplicate edges")

    # spanning forest by union-find over the edges, potentials phi(v) in Z^beta along the forest (BFS)
    adj = [Tuple{Int,Int,Int}[] for _ in 1:V]   # (neighbor, edge index, sign: +1 if traversed low -> high)
    for (k, s) in enumerate(E1)
        a, b = s.vertices
        push!(adj[a], (b, k, 1)); push!(adj[b], (a, k, -1))
    end
    H = Matrix{Int}(h1)               # beta x E integer
    beta = size(H, 1)
    phi = zeros(Int, beta, V)
    comp = zeros(Int, V); ncomp = 0
    in_tree = falses(E)
    for root in 1:V
        comp[root] != 0 && continue
        ncomp += 1
        comp[root] = ncomp
        queue = [root]
        while !isempty(queue)
            u = popfirst!(queue)
            for (v, k, sgn) in adj[u]
                if comp[v] == 0
                    comp[v] = ncomp; in_tree[k] = true
                    # path root -> u, then edge u -> v: low->high has sign +1, so u -> v contributes sgn * h1[:, k]
                    phi[:, v] = phi[:, u] .+ sgn .* H[:, k]
                    push!(queue, v)
                end
            end
        end
    end
    dimZ1 = E - (V - ncomp)
    nontree = findall(!, in_tree)
    length(nontree) == dimZ1 || error("forest bookkeeping: $(length(nontree)) vs $dimZ1")
    Ann = zeros(Int, beta, length(nontree))
    for (c, k) in enumerate(nontree)
        a, b = E1[k].vertices   # edge a -> b is positive and closes the cycle a -> b -> root -> a
        Ann[:, c] = H[:, k] .+ phi[:, a] .- phi[:, b]
    end

    # triangle boundaries: [a,b,c] -> [b,c] - [a,c] + [a,b]
    cols = Vector{Vector{Tuple{Int,Int}}}(undef, T)
    cocycle_ok = true
    for (t, s) in enumerate(E2)
        a, b, c = s.vertices
        e1 = eidx[[b, c]]; e2 = eidx[[a, c]]; e3 = eidx[[a, b]]
        cols[t] = sort([(e1, 1), (e2, -1), (e3, 1)])
        # h1 * d_2 = 0 over Z
        for r in 1:beta
            H[r, e1] - H[r, e2] + H[r, e3] == 0 || (cocycle_ok = false)
        end
    end
    println("cocycle property h1 * d_2 = 0 over Z: $cocycle_ok, components of the nerve: $ncomp, dim Z_1 = $dimZ1")

    res = Dict{String,Any}()
    for p in fields
        CS.is_prime(p) || error("$p is not a prime")
        rk2 = rank_mod_p(cols, p)
        betap = dimZ1 - rk2
        annrk = beta == 0 ? 0 : dense_rank_mod_p(Ann, p)
        res["F_$p"] = Dict("rank_d2" => rk2, "beta_1_Y" => betap, "annotation_rank_on_H1" => annrk,
                           "annotation_faithful" => (annrk == betap))
        println("F_$p: rank d_2 = $rk2, beta_1(Y; F_$p) = $betap, rank of the annotation on H_1 = $annrk, faithful: $(annrk == betap)")
        flush(stdout)
    end
    out = Dict("label" => o["label"], "positions" => o["positions"], "boxsize" => boxsize, "sb_radius" => sb_radius, "stride" => stride,
        "n_samples" => size(X, 2), "n_boxes" => V, "n_edges" => E, "n_triangles" => T, "n_components" => ncomp, "dim_Z1" => dimZ1,
        "beta_package_size_h1" => beta_pkg, "h1_size" => collect(size(h1)), "cocycle_h1_d2_zero_over_Z" => cocycle_ok,
        "max_abs_h1_entry" => isempty(H) ? 0 : maximum(abs, H), "fields" => res,
        "method" => "beta_1(Y;F_p) = dim Z_1 - rank_p(d_2) on the nerve (clique complex of box centers, Chebyshev distance <= 1) from the carrier of the run's Y; annotation rank = rank_p of h1 on spanning-forest fundamental cycles")
    write_json(o["out"], out)
end

main(ARGS)
