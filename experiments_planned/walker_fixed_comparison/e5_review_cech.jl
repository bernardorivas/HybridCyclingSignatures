# Independent review (2026-11-19) of the E5 fixed-comparison runs: degree-one persistence of the Čech nerve of a
# finite set in Z_C = R^d x R^d, d_C((p,u),(q,w)) = max(|p - q|, C |u - w|), over F_p, truncated at T.
# Written from scratch; shares no code with cech_h1.jl. Differences in method: the triangles are enumerated
# explicitly and sorted by (value, i, j, k) lexicographically, the minimum enclosing ball of three points is computed
# from the Gram determinant of the vectors, and the coboundary columns are reduced as sorted sparse vectors, with
# explicit storage of every column that needed a reduction.
#
# Filtration in radius units: vertex 0, edge d_C/2, triangle max(meb(pos), C meb(dir)). The nerve of the open d_C
# balls of radius R is the set of simplices with value < R.
#
# Usage: julia e5_review_cech.jl <points.csv> <npos> <C> <T> <p1,p2,...> <out_prefix>
#        julia e5_review_cech.jl --selftest
# Output <out_prefix>_F<p>.csv: birth,death (Inf if alive at T), positive persistence only.

using DelimitedFiles
using LinearAlgebra
using Random

function meb_sq(a::AbstractVector{Float64}, b::AbstractVector{Float64}, c::AbstractVector{Float64})
    # squared radius of the minimum enclosing ball of three points
    u = b .- a; v = c .- a; w = c .- b
    uu = dot(u, u); vv = dot(v, v); ww = dot(w, w); uv = dot(u, v)
    # obtuse or right at some vertex: the longest side is a diameter
    L = max(uu, vv, ww)
    if L == uu && uu >= vv + ww || L == vv && vv >= uu + ww || L == ww && ww >= uu + vv
        return L / 4
    end
    G = uu * vv - uv * uv          # (2 area)^2
    G <= 0 && return L / 4
    return uu * vv * ww / (4 * G)  # circumradius^2 = (|u| |v| |w|)^2 / (4 (2 area)^2)
end

function tri_value(P::Matrix{Float64}, U::Matrix{Float64}, C::Float64, i, j, k)
    rp = sqrt(meb_sq(view(P, :, i), view(P, :, j), view(P, :, k)))
    ru = sqrt(meb_sq(view(U, :, i), view(U, :, j), view(U, :, k)))
    return max(rp, C * ru)
end

struct Complex2
    N::Int
    ev::Vector{Float64}        # edge values in filtration order
    ea::Vector{Int32}; eb::Vector{Int32}
    tv::Vector{Float64}        # triangle values in filtration order
    ti::Vector{Int32}; tj::Vector{Int32}; tk::Vector{Int32}
    cof_ptr::Vector{Int}       # CSR: edge -> (triangle index, sign)
    cof_tri::Vector{Int32}
    cof_sgn::Vector{Int8}
end

function build(P::Matrix{Float64}, U::Matrix{Float64}, C::Float64, T::Float64)
    N = size(P, 2)
    E = fill(Inf, N, N)
    for j in 1:N, i in 1:j-1
        dp = norm(view(P, :, i) .- view(P, :, j)); du = norm(view(U, :, i) .- view(U, :, j))
        E[i, j] = E[j, i] = max(dp, C * du) / 2
    end
    elist = [(E[i, j], i, j) for j in 1:N for i in 1:j-1 if E[i, j] <= T]
    sort!(elist)
    eid = zeros(Int, N, N)
    for (n, (_, i, j)) in enumerate(elist)
        eid[i, j] = n; eid[j, i] = n
    end
    tl = Tuple{Float64,Int32,Int32,Int32}[]
    for i in 1:N, j in i+1:N
        E[i, j] <= T || continue
        for k in j+1:N
            (E[i, k] <= T && E[j, k] <= T) || continue
            v = tri_value(P, U, C, i, j, k)
            # a triangle never precedes its edges (the meb radius is at least half of every side)
            v = max(v, E[i, j], E[i, k], E[j, k])
            v <= T && push!(tl, (v, Int32(i), Int32(j), Int32(k)))
        end
    end
    sort!(tl)
    nt = length(tl)
    ne = length(elist)
    cnt = zeros(Int, ne + 1)
    for (_, i, j, k) in tl
        cnt[eid[i, j]] += 1; cnt[eid[i, k]] += 1; cnt[eid[j, k]] += 1
    end
    ptr = ones(Int, ne + 1)
    for e in 1:ne
        ptr[e+1] = ptr[e] + cnt[e]
    end
    fill!(cnt, 0)
    ctri = zeros(Int32, 3nt); csgn = zeros(Int8, 3nt)
    for (t, (_, i, j, k)) in enumerate(tl)
        # boundary of [i,j,k] = [j,k] - [i,k] + [i,j]
        for (e, s) in ((eid[j, k], Int8(1)), (eid[i, k], Int8(-1)), (eid[i, j], Int8(1)))
            pos = ptr[e] + cnt[e]; cnt[e] += 1
            ctri[pos] = t; csgn[pos] = s
        end
    end
    # sort each edge's cofaces by triangle index (the filtration order)
    for e in 1:ne
        r = ptr[e]:ptr[e+1]-1
        perm = sortperm(view(ctri, r))
        ctri[r] = ctri[r][perm]; csgn[r] = csgn[r][perm]
    end
    return Complex2(N, [x[1] for x in elist], Int32[x[2] for x in elist], Int32[x[3] for x in elist],
                    [x[1] for x in tl], [x[2] for x in tl], [x[3] for x in tl], [x[4] for x in tl], ptr, ctri, csgn)
end

# sparse column: sorted triangle indices with coefficients in 1..p-1
function cob(K::Complex2, e::Int, p::Int)
    r = K.cof_ptr[e]:K.cof_ptr[e+1]-1
    return (Vector{Int32}(K.cof_tri[r]), [mod(Int(s), p) for s in K.cof_sgn[r]])
end

function axpy(ai::Vector{Int32}, av::Vector{Int}, f::Int, bi::Vector{Int32}, bv::Vector{Int}, p::Int)
    # a + f b over F_p, sorted merge, zeros dropped
    ci = Int32[]; cv = Int[]
    sizehint!(ci, length(ai) + length(bi)); sizehint!(cv, length(ai) + length(bi))
    x = 1; y = 1
    while x <= length(ai) || y <= length(bi)
        if y > length(bi) || (x <= length(ai) && ai[x] < bi[y])
            push!(ci, ai[x]); push!(cv, av[x]); x += 1
        elseif x > length(ai) || bi[y] < ai[x]
            v = mod(f * bv[y], p)
            v != 0 && (push!(ci, bi[y]); push!(cv, v))
            y += 1
        else
            v = mod(av[x] + f * bv[y], p)
            v != 0 && (push!(ci, ai[x]); push!(cv, v))
            x += 1; y += 1
        end
    end
    return ci, cv
end

function persistence(K::Complex2, p::Int)
    ne = length(K.ev)
    # degree 0: union-find in filtration order; merging edges are cleared (paired with vertices)
    parent = collect(1:K.N)
    find(x) = (while parent[x] != x; parent[x] = parent[parent[x]]; x = parent[x]; end; x)
    neg = falses(ne)
    for e in 1:ne
        a = find(Int(K.ea[e])); b = find(Int(K.eb[e]))
        a != b && (parent[max(a, b)] = min(a, b); neg[e] = true)
    end
    owner = Dict{Int32,Int}()                       # pivot triangle -> edge
    stored = Dict{Int,Tuple{Vector{Int32},Vector{Int}}}()  # reduced columns that differ from the coboundary
    bars = Tuple{Float64,Float64}[]
    nred = 0
    for e in ne:-1:1
        neg[e] && continue
        ci, cv = cob(K, e, p)
        modified = false
        while !isempty(ci)
            piv = ci[1]
            haskey(owner, piv) || break
            e2 = owner[piv]
            bi, bv = haskey(stored, e2) ? stored[e2] : cob(K, e2, p)
            f = mod(-cv[1] * invmod(bv[1], p), p)
            ci, cv = axpy(ci, cv, f, bi, bv, p)
            modified = true; nred += 1
        end
        if isempty(ci)
            push!(bars, (K.ev[e], Inf))
        else
            owner[ci[1]] = e
            modified && (stored[e] = (ci, cv))
            d = K.tv[ci[1]]
            d > K.ev[e] && push!(bars, (K.ev[e], d))
        end
    end
    return sort(bars), count(neg), nred, length(stored)
end

function readpts(path, npos)
    X = readdlm(path, ' ', Float64)
    size(X, 2) == 2npos || error("columns")
    return permutedims(X[:, 1:npos]), permutedims(X[:, npos+1:2npos])
end

# brute force: beta_1 of {value < R} over F_p by dense elimination (for the self-test only)
function rank_mod(A::Matrix{Int}, p::Int)
    A = mod.(A, p); m, n = size(A); r = 0
    for c in 1:n
        piv = findfirst(i -> A[i, c] != 0, r+1:m)
        piv === nothing && continue
        piv += r; r += 1
        A[[r, piv], :] = A[[piv, r], :]
        inv = invmod(A[r, c], p)
        A[r, :] = mod.(A[r, :] .* inv, p)
        for i in 1:m
            i != r && A[i, c] != 0 && (A[i, :] = mod.(A[i, :] .- A[i, c] .* A[r, :], p))
        end
        r == m && break
    end
    return r
end

function beta1_brute(P, U, C, R, p)
    N = size(P, 2)
    E = [(i, j) for j in 1:N for i in 1:j-1 if max(norm(P[:, i] - P[:, j]), C * norm(U[:, i] - U[:, j])) / 2 < R]
    eidx = Dict(e => n for (n, e) in enumerate(E))
    Tr = [(i, j, k) for i in 1:N for j in i+1:N for k in j+1:N
          if haskey(eidx, (i, j)) && haskey(eidx, (i, k)) && haskey(eidx, (j, k)) && tri_value(P, U, C, i, j, k) < R]
    d1 = zeros(Int, N, length(E))
    for (n, (i, j)) in enumerate(E)
        d1[i, n] = -1; d1[j, n] = 1
    end
    d2 = zeros(Int, length(E), length(Tr))
    for (n, (i, j, k)) in enumerate(Tr)
        d2[eidx[(j, k)], n] = 1; d2[eidx[(i, k)], n] = -1; d2[eidx[(i, j)], n] = 1
    end
    r1 = isempty(E) ? 0 : rank_mod(d1, p)
    r2 = isempty(Tr) ? 0 : rank_mod(d2, p)
    return length(E) - r1 - r2
end

beta1_bars(bars, R) = count(b -> b[1] < R <= b[2], bars)

function selftest()
    ok = true
    # 1. 60 points on the unit circle, constant directions: one bar [sin(pi/60), 1)
    n = 60
    P = vcat(cos.(2pi .* (0:n-1) ./ n)', sin.(2pi .* (0:n-1) ./ n)')
    U = repeat([1.0, 0.0], 1, n)
    K = build(P, U, 0.3, 1.5)
    for p in (2, 43)
        bars, _, _, _ = persistence(K, p)
        long = [b for b in bars if b[2] - b[1] > 1e-6]
        good = length(long) == 1 && abs(long[1][1] - sin(pi / n)) < 1e-12 && abs(long[1][2] - 1.0) < 1e-9
        println("circle p=$p bars=$long ok=$good"); ok &= good
    end
    # 2. Veronese image of a sample of RP^2: an F_2 bar absent over F_43
    rng = MersenneTwister(7)
    m = 250
    kk = 0:m-1   # Fibonacci points on the sphere (a well-spread sample)
    zz = 1 .- 2 .* (kk .+ 0.5) ./ m; rr = sqrt.(1 .- zz .^ 2); aa = pi * (3 - sqrt(5)) .* kk
    V = vcat((rr .* cos.(aa))', (rr .* sin.(aa))', zz')
    P2 = vcat(V[1:1, :] .^ 2, V[2:2, :] .^ 2, V[3:3, :] .^ 2, sqrt(2) .* V[1:1, :] .* V[2:2, :],
              sqrt(2) .* V[1:1, :] .* V[3:3, :], sqrt(2) .* V[2:2, :] .* V[3:3, :])
    U2 = zeros(6, m); U2[1, :] .= 1.0
    T2 = 0.75
    K2 = build(P2, U2, 0.3, T2)
    b2, _, _, _ = persistence(K2, 2); b43, _, _, _ = persistence(K2, 43)
    l2 = maximum(b -> min(b[2], T2) - b[1], b2); l43 = isempty(b43) ? 0.0 : maximum(b -> min(b[2], T2) - b[1], b43)
    good = l2 > 0.2 && l43 < 0.1
    println("RP2 longest F2 bar $(l2) $(b2[argmax([min(b[2], T2) - b[1] for b in b2])]), longest F43 bar $(l43) ok=$good"); ok &= good
    ok3 = true
    # 3. random noisy loops with random directions: barcode against brute-force beta_1 at many radii
    for trial in 1:4
        n3 = 20
        th = sort(2pi .* rand(rng, n3))
        P3 = vcat((cos.(th) .+ 0.15 .* randn(rng, n3))', (sin.(th) .+ 0.15 .* randn(rng, n3))', 0.1 .* randn(rng, 1, n3))
        U3 = randn(rng, 3, n3); U3 ./= sqrt.(sum(U3 .^ 2, dims=1))
        Cc = 0.3 + 0.4 * rand(rng)
        K3 = build(P3, U3, Cc, 2.0)
        for p in (2, 43)
            bars, _, _, _ = persistence(K3, p)
            for R in range(0.02, 1.2, length=15)
                bb = beta1_brute(P3, U3, Cc, R, p); bp = beta1_bars(bars, R)
                if bb != bp
                    println("MISMATCH trial=$trial p=$p R=$R brute=$bb bars=$bp"); ok = false; ok3 = false
                end
            end
        end
    end
    println("random loops vs brute force: ", ok3 ? "all agree" : "mismatch")
    println(ok ? "SELFTEST PASSED" : "SELFTEST FAILED")
end

function main(args)
    if length(args) == 1 && args[1] == "--selftest"
        return selftest()
    end
    path, npos, C, T, primes, pref = args[1], parse(Int, args[2]), parse(Float64, args[3]), parse(Float64, args[4]),
        parse.(Int, split(args[5], ",")), args[6]
    P, U = readpts(path, npos)
    t0 = time()
    K = build(P, U, C, T)
    println("built N=$(K.N) edges=$(length(K.ev)) triangles=$(length(K.tv)) T=$T seconds=$(round(time()-t0, digits=1))")
    flush(stdout)
    for p in primes
        out = "$(pref)_F$(p).csv"
        isfile(out) && (println("exists, skipped: $out"); continue)
        t1 = time()
        bars, nneg, nred, nst = persistence(K, p)
        open(out * ".tmp", "w") do io
            println(io, "birth,death")
            for (b, d) in bars
                println(io, repr(b), ",", repr(d))
            end
        end
        mv(out * ".tmp", out)
        println("F_$p bars=$(length(bars)) cleared=$nneg reductions=$nred stored=$nst seconds=$(round(time()-t1, digits=1))")
        flush(stdout)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
