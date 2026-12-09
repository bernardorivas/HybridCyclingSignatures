# Degree-one persistence of the Čech (or Rips) filtration of a finite set in Z_C = R^d x R^d with
# d_C((p,u),(q,w)) = max(|p - q|, C |u - w|), over F_p for any prime p (walker fixed-comparison experiment).
#
# Usage (single-threaded):
#   julia cech_h1.jl <points.csv> <npos> <C> <Rcap> <p> <cech|rips> <out.csv>
# points.csv: space-delimited rows (p_1..p_npos, u_1..u_npos).
# Filtration in radius units R. Čech: a vertex at 0, an edge at d_C/2, a triangle at max(meb(pos), C meb(dir)),
# meb the radius of the minimum enclosing Euclidean ball of three points from the side lengths. Since a d_C ball of
# radius R is the product of the positional ball of radius R and the directional ball of radius R/C, the open
# balls of radius R around a set of points meet iff both minimum enclosing ball radii are below R and R/C, so
# the sublevel set {value < R} is the nerve of the open d_C balls of radius R. Rips: a triangle at the largest of
# its edge values (edge length / 2).
# Output rows: birth, death in R units (Inf if alive at Rcap). Reduction of the coboundary matrix with the edges
# in reverse filtration order and the degree-zero merging edges cleared, as in
# experiments_planned/embedding_independence/rips_h1.jl, with general p and a general triangle value.

using DelimitedFiles

function meb3(a::Float64, b::Float64, c::Float64)
    # a, b, c side lengths
    x, y, z = sort((a, b, c); rev=true)
    if x * x >= y * y + z * z
        return x / 2
    end
    s = (x + y + z) * (-x + y + z) * (x - y + z) * (x + y - z)
    s <= 0 && return x / 2
    return x * y * z / sqrt(s)
end

function matrices(X::Matrix{Float64}, npos::Int)
    N = size(X, 1)
    Xt = permutedims(X)
    Dp = zeros(N, N); Du = zeros(N, N)
    @inbounds for j in 1:N, i in 1:j-1
        sp = 0.0; su = 0.0
        for k in 1:npos
            d = Xt[k, i] - Xt[k, j]; sp += d * d
        end
        for k in npos+1:2npos
            d = Xt[k, i] - Xt[k, j]; su += d * d
        end
        Dp[i, j] = Dp[j, i] = sqrt(sp)
        Du[i, j] = Du[j, i] = sqrt(su)
    end
    return Dp, Du
end

tri_key(a, b, c) = Int64(binomial(Int64(c - 1), 3) + binomial(Int64(b - 1), 2) + (a - 1))

struct Filt
    Dp::Matrix{Float64}
    Du::Matrix{Float64}
    E::Matrix{Float64}   # edge values
    C::Float64
    cech::Bool
end

@inline function tval(F::Filt, i, j, k)
    if F.cech
        return max(meb3(F.Dp[i, j], F.Dp[i, k], F.Dp[j, k]), F.C * meb3(F.Du[i, j], F.Du[i, k], F.Du[j, k]))
    else
        return max(F.E[i, j], F.E[i, k], F.E[j, k])
    end
end

function add_coboundary!(acc::Dict{Int64,Int}, diam::Dict{Int64,Float64}, F::Filt, T, i, j, factor, p)
    N = size(F.E, 1)
    @inbounds for k in 1:N
        (k == i || k == j) && continue
        (F.E[i, k] > T || F.E[j, k] > T) && continue
        dm = tval(F, i, j, k)
        dm > T && continue
        if k < i
            key = tri_key(k, i, j); s = 1
        elseif k < j
            key = tri_key(i, k, j); s = -1
        else
            key = tri_key(i, j, k); s = 1
        end
        v = mod(get(acc, key, 0) + factor * s, p)
        if v == 0
            delete!(acc, key)
        else
            acc[key] = v
            diam[key] = dm
        end
    end
end

function min_coface(F::Filt, T, i, j)
    N = size(F.E, 1)
    best_key = Int64(-1); best_d = Inf; best_s = 0
    @inbounds for k in 1:N
        (k == i || k == j) && continue
        (F.E[i, k] > T || F.E[j, k] > T) && continue
        dm = tval(F, i, j, k)
        dm > T && continue
        dm > best_d && continue
        if k < i
            key = tri_key(k, i, j); s = 1
        elseif k < j
            key = tri_key(i, k, j); s = -1
        else
            key = tri_key(i, j, k); s = 1
        end
        if dm < best_d || key < best_key
            best_d = dm; best_key = key; best_s = s
        end
    end
    return best_key, best_d, best_s
end

function pivot_of(acc::Dict{Int64,Int}, diam::Dict{Int64,Float64})
    best_key = Int64(-1); best_d = Inf
    for (k, _) in acc
        d = diam[k]
        if d < best_d || (d == best_d && k < best_key)
            best_d = d; best_key = k
        end
    end
    return best_key, best_d
end

function uf_find!(parent::Vector{Int}, x::Int)
    while parent[x] != x
        parent[x] = parent[parent[x]]
        x = parent[x]
    end
    return x
end

function barcode(F::Filt, T::Float64, p::Int)
    N = size(F.E, 1)
    I = Int[]; J = Int[]; Ls = Float64[]
    @inbounds for j in 1:N, i in 1:j-1
        if F.E[i, j] <= T
            push!(I, i); push!(J, j); push!(Ls, F.E[i, j])
        end
    end
    keys = [Int64(binomial(Int64(J[e] - 1), 2) + I[e] - 1) for e in eachindex(I)]
    order = sortperm(collect(zip(Ls, keys)))
    parent = collect(1:N)
    cleared = falses(length(I))
    for e in order
        a = uf_find!(parent, I[e]); b = uf_find!(parent, J[e])
        if a != b
            parent[max(a, b)] = min(a, b)
            cleared[e] = true
        end
    end
    pivots = Dict{Int64,Tuple{Int,Int}}()
    V = Dict{Int,Vector{Tuple{Int,Int}}}()
    bars = Tuple{Float64,Float64}[]
    for e in Iterators.reverse(order)
        cleared[e] && continue
        pk0, pd0, s0 = min_coface(F, T, I[e], J[e])
        if pk0 < 0
            push!(bars, (Ls[e], Inf))
            continue
        end
        if !haskey(pivots, pk0)
            pivots[pk0] = (e, mod(s0, p))
            V[e] = [(e, 1)]
            pd0 > Ls[e] && push!(bars, (Ls[e], pd0))
            continue
        end
        acc = Dict{Int64,Int}(); diam = Dict{Int64,Float64}()
        add_coboundary!(acc, diam, F, T, I[e], J[e], 1, p)
        col = Dict{Int,Int}(e => 1)
        while true
            if isempty(acc)
                push!(bars, (Ls[e], Inf))
                break
            end
            pk, pd = pivot_of(acc, diam)
            if haskey(pivots, pk)
                e2, c2 = pivots[pk]
                factor = mod(-acc[pk] * invmod(c2, p), p)
                for (f, cf) in V[e2]
                    add_coboundary!(acc, diam, F, T, I[f], J[f], mod(factor * cf, p), p)
                    v = mod(get(col, f, 0) + factor * cf, p)
                    if v == 0
                        delete!(col, f)
                    else
                        col[f] = v
                    end
                end
            else
                pivots[pk] = (e, acc[pk])
                V[e] = [(f, cf) for (f, cf) in col]
                pd > Ls[e] && push!(bars, (Ls[e], pd))
                break
            end
        end
    end
    return bars, length(I), count(cleared)
end

function main(args)
    path, npos, C, T, p, mode, out = args[1], parse(Int, args[2]), parse(Float64, args[3]), parse(Float64, args[4]),
        parse(Int, args[5]), args[6], args[7]
    isfile(out) && (println("exists, skipped: $out"); return)
    X = readdlm(path, ' ', Float64)
    size(X, 2) == 2npos || error("expected $(2npos) columns")
    Dp, Du = matrices(X, npos)
    E = max.(Dp, C .* Du) ./ 2
    F = Filt(Dp, Du, E, C, mode == "cech")
    mode in ("cech", "rips") || error("mode")
    t0 = time()
    bars, ne, nc = barcode(F, T, p)
    open(out * ".tmp", "w") do io
        println(io, "birth,death")
        for (b, d) in sort(bars)
            println(io, repr(b), ",", repr(d))
        end
    end
    mv(out * ".tmp", out; force=false)
    println("$mode $path p=$p Rcap=$T N=$(size(X,1)) edges=$ne cleared=$nc bars=$(length(bars)) seconds=$(round(time()-t0, digits=1))")
end

main(ARGS)
