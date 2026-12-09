# Independent review of the E2 F_43 rerun (2026-11-19). Written from scratch: shares no code with
# signature_modes.jl, cha_common.jl, independent_checks.jl, fu_prime_betti.jl or f43_e2_fields.py.
#
# Uses from CyclingSignatures.jl only what defines the object: the comparison space Y
# (sb_cubical_vr_comparison_space_via_cover), its integer cohomology basis h1, the package's sphere-bundle
# box walker edge_boxes_sphere_bundle and induced_one_chain (drop boxes outside Y, fix_edge).
# Everything else is our own: loading, d_C, endpoint boxes, the corrected / literal branch choice, the
# pair enumeration, the segment graphs, a depth-first spanning forest with F_p potentials, Gaussian
# elimination mod p, and beta_1(Y; F_p) from our own nerve (clique complex of our own box centers at
# Chebyshev distance <= 1) by dense-free sparse elimination of d_1 and d_2.
#
# Rank convention (as the audit): an edge (i, j) of a segment enters at d_C(i, j); in mode curve every
# consecutive edge enters at 0. The rank at t is the rank over F_p of the image of the cycle space of the
# graph of edges with value <= t in H_1(Y; F_p), read through h1.
#
# julia --project=<code>/period_doubling/julia f43_e2_review_ranks.jl --positions P --tangents T --boxsize b \
#   --sb-radius 1 --starts S --thresholds t1,t2 --fields 2,3,43 --maps corrected,literal --out OUT.csv [--betti-out B.txt]

using CyclingSignatures
using LinearAlgebra
using SparseArrays

const PKG = CyclingSignatures

function getarg(args, key, default)
    k = findfirst(==("--" * key), args)
    k === nothing && return default
    return args[k+1]
end

function read_matrix(path)
    rows = Vector{Vector{Float64}}()
    for ln in eachline(path)
        s = strip(ln)
        isempty(s) && continue
        push!(rows, parse.(Float64, split(s)))
    end
    return reduce(hcat, rows)          # columns = samples
end

function read_starts(path)
    segs = Tuple{Int,Int,Int}[]        # (length, run, start)
    for (k, ln) in enumerate(eachline(path))
        k == 1 && continue
        s = strip(ln); isempty(s) && continue
        f = parse.(Int, split(s, ","))
        push!(segs, (f[1], f[2], f[3]))
    end
    return segs
end

# own box of a sphere-bundle point (positions in box units, directions scaled to sup norm sb)
function own_box(x, d, bs, sb)
    b = Vector{Int}(undef, 2d)
    m = maximum(abs, @view x[d+1:2d])
    for i in 1:d
        b[i] = round(Int, x[i] / bs)
        b[d+i] = round(Int, sb * x[d+i] / m)
    end
    return b
end

function own_edge_boxes(x1, x2, d, bs, sb, corrected::Bool)
    b1 = own_box(x1, d, bs, sb); b2 = own_box(x2, d, bs, sb)
    dist = maximum(abs.(b1 .- b2))
    dist == 0 && return [b1]
    dist == 1 && return [b1, b2]
    u1 = x1[d+1:2d] ./ maximum(abs, x1[d+1:2d]); u2 = x2[d+1:2d] ./ maximum(abs, x2[d+1:2d])
    p1 = corrected ? x1[1:d] ./ bs : x1[1:d]
    p2 = corrected ? x2[1:d] ./ bs : x2[1:d]
    return PKG.edge_boxes_sphere_bundle(p1, p2, u1, u2, sb)
end

# ---- linear algebra mod p ------------------------------------------------------------------------------
"""Try to add v (mod p) to the echelon basis B (pivot => row). Returns true if v was independent."""
function add_vector!(B::Dict{Int,Vector{Int}}, v::Vector{Int}, p::Int)
    w = mod.(v, p)
    while true
        piv = findfirst(!=(0), w)
        piv === nothing && return false
        if haskey(B, piv)
            b = B[piv]
            f = w[piv]
            w = mod.(w .- f .* b, p)
        else
            inv = invmod(w[piv], p)
            B[piv] = mod.(w .* inv, p)
            return true
        end
    end
end

"""Sparse rank mod p of columns given as Dict(row => value), eliminating on the smallest row index."""
function sparse_rank(cols::Vector{Dict{Int,Int}}, p::Int)
    piv = Dict{Int,Dict{Int,Int}}()
    rk = 0
    for c0 in cols
        c = Dict{Int,Int}()
        for (r, v) in c0
            vv = mod(v, p); vv != 0 && (c[r] = vv)
        end
        while !isempty(c)
            r = minimum(keys(c))
            if haskey(piv, r)
                b = piv[r]; f = c[r]
                for (k, v) in b
                    nv = mod(get(c, k, 0) - f * v, p)
                    nv == 0 ? delete!(c, k) : (c[k] = nv)
                end
            else
                inv = invmod(c[r], p)
                for k in collect(keys(c)); c[k] = mod(c[k] * inv, p); end
                piv[r] = c; rk += 1
                break
            end
        end
    end
    return rk
end

function own_betti1(boxes::Vector{Vector{Int}}, p::Int)
    V = length(boxes)
    idx = Dict(b => k for (k, b) in enumerate(boxes))
    cheb(a, b) = maximum(abs.(a .- b))
    nbr = [Int[] for _ in 1:V]
    # neighbors: distinct boxes at Chebyshev distance 1 (pairwise test, V is small)
    for k in 1:V, j in k+1:V
        cheb(boxes[k], boxes[j]) == 1 && push!(nbr[k], j)
    end
    edges = Tuple{Int,Int}[]
    for a in 1:V, b in nbr[a]; push!(edges, (a, b)); end
    eid = Dict(e => k for (k, e) in enumerate(edges))
    tris = Tuple{Int,Int,Int}[]
    for a in 1:V, b in nbr[a], c in nbr[b]
        c in nbr[a] && push!(tris, (a, b, c))
    end
    d1 = [Dict(a => -1, b => 1) for (a, b) in edges]
    d2 = [Dict(eid[(b, c)] => 1, eid[(a, c)] => -1, eid[(a, b)] => 1) for (a, b, c) in tris]
    r1 = sparse_rank(d1, p); r2 = sparse_rank(d2, p)
    return length(edges) - r1 - r2, V, length(edges), length(tris)
end

# ---- segment rank --------------------------------------------------------------------------------------
"""Rank over F_p of the image of the cycle space of the graph on s:e with the given edges.
edges: vector of (i, j, ann) with ann the integer annotation of the oriented edge i -> j."""
function segment_rank(s, e, edges, beta, p)
    beta == 0 && return 0
    n = e - s + 1
    adj = [Tuple{Int,Int}[] for _ in 1:n]          # (neighbor local, edge index)
    for (k, (i, j, _)) in enumerate(edges)
        push!(adj[i-s+1], (j - s + 1, k)); push!(adj[j-s+1], (i - s + 1, k))
    end
    pot = [Int[] for _ in 1:n]
    seen = falses(n)
    tree = falses(length(edges))
    for root in 1:n
        seen[root] && continue
        seen[root] = true; pot[root] = zeros(Int, beta)
        stack = [root]
        while !isempty(stack)
            u = pop!(stack)
            for (w, k) in adj[u]
                seen[w] && continue
                seen[w] = true; tree[k] = true
                i, j, a = edges[k]
                # orientation: edge goes i -> j; pot(w) = pot(u) + a if u is i, else pot(u) - a
                pot[w] = (u == i - s + 1) ? mod.(pot[u] .+ a, p) : mod.(pot[u] .- a, p)
                push!(stack, w)
            end
        end
    end
    B = Dict{Int,Vector{Int}}()
    rk = 0
    for (k, (i, j, a)) in enumerate(edges)
        tree[k] && continue
        v = pot[i-s+1] .+ a .- pot[j-s+1]
        if add_vector!(B, v, p)
            rk += 1
            rk == beta && break
        end
    end
    return rk
end

function main(args)
    pos = getarg(args, "positions", ""); tan = getarg(args, "tangents", "")
    bs = parse(Float64, getarg(args, "boxsize", "")); sbf = parse(Float64, getarg(args, "sb-radius", "1"))
    sb = isinteger(sbf) ? Int(sbf) : sbf
    segs = read_starts(getarg(args, "starts", ""))
    ts = parse.(Float64, split(getarg(args, "thresholds", ""), ","))
    fields = parse.(Int, split(getarg(args, "fields", "2,43"), ","))
    maps = split(getarg(args, "maps", "corrected"), ",")
    modes = split(getarg(args, "modes", "curve,cloud"), ",")
    out = getarg(args, "out", "")
    bout = getarg(args, "betti-out", "")

    X = read_matrix(pos); T = read_matrix(tan)
    for k in 1:size(T, 2); T[:, k] ./= norm(T[:, k]); end
    d = size(X, 1); n = size(X, 2)
    M = [X; T]
    cs = PKG.sb_cubical_vr_comparison_space_via_cover(M, bs, sb)
    car = PKG.carrier(cs)
    H = Matrix{Int}(car.h1); beta = size(H, 1)
    # own boxes against the package's
    myb = sort(unique([own_box(M[:, k], d, bs, sb) for k in 1:n]))
    pk = [collect(c) for c in eachcol(car.pts)]
    println("samples $n, d $d, beta_package $beta, own boxes $(length(myb)), package boxes $(length(pk)), equal: $(myb == pk)")
    flush(stdout)
    if !isempty(bout)
        open(bout, "w") do io
            println(io, "own_boxes_equal_package=$(myb == pk) beta_package=$beta")
            for p in fields
                b1, V, E, Tn = own_betti1(myb, p)
                println(io, "F_$p beta_1_Y=$b1 V=$V E=$E T=$Tn")
                println("F_$p: own beta_1(Y) = $b1 (V $V, E $E, T $Tn)"); flush(stdout)
            end
        end
    end

    C = bs * sb
    dC(i, j) = max(norm(@view(X[:, i]) .- @view(X[:, j])), C * norm(@view(T[:, i]) .- @view(T[:, j])))
    Lmax = maximum(first.(segs))
    tmax = maximum(ts)
    # all pairs i < j with j - i < Lmax and d_C <= tmax, plus every consecutive pair
    pairs = Tuple{Int,Int,Float64}[]
    for i in 1:n, j in i+1:min(n, i + Lmax - 1)
        dd = dC(i, j)
        (dd <= tmax || j == i + 1) && push!(pairs, (i, j, dd))
    end
    println("pairs mapped: $(length(pairs))"); flush(stdout)
    ann = Dict{String,Vector{Union{Nothing,Vector{Int}}}}()
    for mp in maps
        A = Vector{Union{Nothing,Vector{Int}}}(undef, length(pairs))
        nerr = 0
        for (k, (i, j, _)) in enumerate(pairs)
            try
                eb = own_edge_boxes(M[:, i], M[:, j], d, bs, sb, mp == "corrected")
                A[k] = H * Vector(PKG.induced_one_chain(car, eb))
            catch err
                A[k] = nothing; nerr += 1
            end
        end
        ann[mp] = A
        println("map $mp: unmapped edges $nerr"); flush(stdout)
    end
    ndiff = count(k -> ann[maps[1]][k] != ann[maps[end]][k], eachindex(pairs))
    println("edges with different annotation between $(maps[1]) and $(maps[end]): $ndiff"); flush(stdout)

    # pairs by first index
    byi = [Int[] for _ in 1:n]
    for (k, (i, _, _)) in enumerate(pairs); push!(byi[i], k); end

    open(out, "w") do io
        println(io, "field,map,mode,t,length,run,start,rank")
        for p in fields, mp in maps, mode in modes, t in ts
            A = ann[mp]
            for (L, run, s) in segs
                e = s + L - 1
                E = Tuple{Int,Int,Vector{Int}}[]
                for i in s:e, k in byi[i]
                    _, j, dd = pairs[k]
                    j > e && continue
                    A[k] === nothing && continue
                    if dd <= t || (mode == "curve" && j == i + 1)
                        push!(E, (i, j, A[k]))
                    end
                end
                println(io, "$p,$mp,$mode,$t,$L,$run,$s,$(segment_rank(s, e, E, beta, p))")
            end
            println("done F_$p $mp $mode t=$t"); flush(stdout)
        end
    end
end

main(ARGS)
