# Review r2-rev: independent computation of beta_1 of the Cech nerve of the reference set at a fixed R, over F_p.
# Written from scratch by the reviewer (no code shared with cech_h1.jl). Y_R is the union of the open d_C-balls of
# radius R around the reference points, with d_C((p,u),(q,w)) = max(|p-q|, C|u-w|). A finite family of these balls has a
# common point iff the positional points have minimum enclosing ball radius < R and the directional points have minimum
# enclosing ball radius < R/C. beta_1 = |E| - (|V| - #components) - rank d_2 over F_p, by sparse column elimination.
#
# Usage: julia cech_beta1_fixed_R.jl <reference_points.csv> <C> <R> <p> [<p> ...]

using DelimitedFiles

function meb3(a2, b2, c2)
    # squared side lengths -> radius of the minimum enclosing ball of three points
    m = max(a2, b2, c2)
    s = a2 + b2 + c2
    if 2m >= s                      # right or obtuse (longest side squared >= sum of the other two)
        return sqrt(m) / 2
    end
    a, b, c = sqrt(a2), sqrt(b2), sqrt(c2)
    area16 = (a + b + c) * (-a + b + c) * (a - b + c) * (a + b - c)   # 16 Area^2
    return a * b * c / sqrt(area16)                                   # abc / (4 Area)
end

function reduce_rank(cols::Vector{Vector{Tuple{Int,Int}}}, nE::Int, p::Int)
    pivot = zeros(Int, nE)           # pivot[e] = index into store of the reduced column with low e
    store = Vector{Vector{Tuple{Int,Int}}}()
    rank = 0
    for col0 in cols
        col = copy(col0)
        while !isempty(col)
            lowidx, lowc = col[end]
            k = pivot[lowidx]
            k == 0 && break
            piv = store[k]
            # col <- col - (lowc / piv_low) * piv  over F_p
            pc = piv[end][2]
            factor = mod(lowc * invmod(pc, p), p)
            out = Tuple{Int,Int}[]
            i = j = 1
            while i <= length(col) || j <= length(piv)
                if j > length(piv) || (i <= length(col) && col[i][1] < piv[j][1])
                    push!(out, col[i]); i += 1
                elseif i > length(col) || piv[j][1] < col[i][1]
                    v = mod(-factor * piv[j][2], p)
                    v != 0 && push!(out, (piv[j][1], v)); j += 1
                else
                    v = mod(col[i][2] - factor * piv[j][2], p)
                    v != 0 && push!(out, (col[i][1], v)); i += 1; j += 1
                end
            end
            col = out
        end
        if !isempty(col)
            push!(store, col)
            pivot[col[end][1]] = length(store)
            rank += 1
        end
    end
    return rank
end

function main(args)
    X = readdlm(args[1], ' ', Float64)
    C = parse(Float64, args[2]); R = parse(Float64, args[3]); primes = parse.(Int, args[4:end])
    n = size(X, 1); d = size(X, 2) ÷ 2
    P2 = zeros(n, n); U2 = zeros(n, n)
    for i in 1:n, j in 1:n
        P2[i, j] = sum(abs2, X[i, 1:d] .- X[j, 1:d])
        U2[i, j] = sum(abs2, X[i, d+1:end] .- X[j, d+1:end])
    end
    # edges: positional distance < 2R and C * directional distance < 2R; ordered by filtration value
    edges = Tuple{Float64,Int,Int}[]
    for j in 1:n, i in 1:j-1
        v = max(sqrt(P2[i, j]), C * sqrt(U2[i, j])) / 2
        v < R && push!(edges, (v, i, j))
    end
    sort!(edges)
    eid = Dict{Tuple{Int,Int},Int}()
    for (k, (_, i, j)) in enumerate(edges)
        eid[(i, j)] = k
    end
    nE = length(edges)
    adj = [Int[] for _ in 1:n]
    for (_, i, j) in edges
        push!(adj[i], j); push!(adj[j], i)
    end
    # components by union-find
    par = collect(1:n)
    fnd(x) = (while par[x] != x; par[x] = par[par[x]]; x = par[x]; end; x)
    for (_, i, j) in edges
        a, b = fnd(i), fnd(j); a != b && (par[a] = b)
    end
    ncomp = length(unique(fnd.(1:n)))
    # triangles of the nerve
    tris = Tuple{Float64,Int,Int,Int}[]
    for i in 1:n
        nb = sort(filter(>(i), adj[i]))
        for a in 1:length(nb), b in a+1:length(nb)
            j, k = nb[a], nb[b]
            haskey(eid, (j, k)) || continue
            rp = meb3(P2[i, j], P2[i, k], P2[j, k])
            ru = meb3(U2[i, j], U2[i, k], U2[j, k])
            v = max(rp, C * ru)
            v < R && push!(tris, (v, eid[(i, j)], eid[(i, k)], eid[(j, k)]))
        end
    end
    sort!(tris)
    for p in primes
        cols = Vector{Vector{Tuple{Int,Int}}}(undef, length(tris))
        for (t, (_, e1, e2, e3)) in enumerate(tris)
            # boundary of [i,j,k] = [j,k] - [i,k] + [i,j], with e1=[i,j], e2=[i,k], e3=[j,k]
            entries = [(e1, 1), (e2, mod(-1, p)), (e3, 1)]
            sort!(entries)
            cols[t] = entries
        end
        t0 = time()
        rk = reduce_rank(cols, nE, p)
        b1 = nE - (n - ncomp) - rk
        println("R=$R p=$p V=$n E=$nE components=$ncomp triangles=$(length(tris)) rank_d2=$rk beta1=$b1 seconds=$(round(time()-t0, digits=1))")
    end
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main(ARGS)
end
