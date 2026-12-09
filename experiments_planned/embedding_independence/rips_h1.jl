# Rips persistence in degree one and cocycle births of subsegments (experiment E2c).
#
# Usage (one process, single-threaded):
#   julia rips_h1.jl batch <jobs.tsv>
# Each line of jobs.tsv is tab-separated: mode, points.csv, metric, then the mode arguments, then the output path.
#   barcode  points.csv  metric  threshold  p                       out.csv
#   births   points.csv  metric  phase.csv  segments.csv  tmax      out.csv
# points.csv is space-delimited, one sample per row. metric is "euclid" or "dC,<npos>,<C>": d_C((p,u),(q,w)) = max(|p - q|, C |u - w|) with p the first npos columns.
#
# barcode: degree-one persistence over F_p of the Vietoris-Rips filtration (edges of length <= t, triangles of diameter <= t), computed up to the threshold by the reduction of the coboundary matrix (columns are the edges in reverse filtration order, edges paired in degree zero are cleared). Output rows: birth, death (Inf for a class alive at the threshold).
# births: for each segment (start, length; 1-based start) the edges of the segment with length <= tmax are added in increasing order to a union-find with integer potentials of the cochain n(i,j) = theta(i,j) - (phase(j) - phase(i)), theta the lift of phase(j) - phase(i) to (-1/2, 1/2]. The gcd g of the cycle sums is tracked; the rank over F_p is 1 iff g != 0 and p does not divide g. Output rows: start, length, birth over F_2, birth over F_3 (Inf if not born by tmax), gcd at tmax (or at the step where it became 1), edges scanned.

using DelimitedFiles
using LinearAlgebra

function parse_metric(spec::AbstractString)
    spec == "euclid" && return (0, 0.0)
    parts = split(spec, ",")
    parts[1] == "dC" || error("unknown metric $spec")
    return (parse(Int, parts[2]), parse(Float64, parts[3]))
end

function distance_matrix(X::Matrix{Float64}, spec::AbstractString)
    npos, C = parse_metric(spec)
    N, m = size(X)
    Xt = permutedims(X)
    D = zeros(Float64, N, N)
    if npos == 0
        @inbounds for j in 1:N, i in 1:j-1
            s = 0.0
            for k in 1:m
                d = Xt[k, i] - Xt[k, j]
                s += d * d
            end
            D[i, j] = sqrt(s); D[j, i] = D[i, j]
        end
    else
        @inbounds for j in 1:N, i in 1:j-1
            sp = 0.0; su = 0.0
            for k in 1:npos
                d = Xt[k, i] - Xt[k, j]; sp += d * d
            end
            for k in npos+1:m
                d = Xt[k, i] - Xt[k, j]; su += d * d
            end
            D[i, j] = max(sqrt(sp), C * sqrt(su)); D[j, i] = D[i, j]
        end
    end
    return D
end

# ---------------------------------------------------------------------------
# Union-find
# ---------------------------------------------------------------------------

function uf_find!(parent::Vector{Int}, x::Int)
    while parent[x] != x
        parent[x] = parent[parent[x]]
        x = parent[x]
    end
    return x
end

# ---------------------------------------------------------------------------
# Barcode
# ---------------------------------------------------------------------------

tri_key(a, b, c) = Int64(binomial(Int64(c - 1), 3) + binomial(Int64(b - 1), 2) + (a - 1))  # a < b < c, 1-based vertices

inv_mod(a, p) = p == 2 ? 1 : (a == 1 ? 1 : 2)  # p in (2, 3)

function add_coboundary!(acc::Dict{Int64,Int}, diam::Dict{Int64,Float64}, D, T, i, j, factor, p)
    L = D[i, j]
    N = size(D, 1)
    @inbounds for k in 1:N
        (k == i || k == j) && continue
        dik = D[i, k]; djk = D[j, k]
        (dik > T || djk > T) && continue
        dm = max(L, dik, djk)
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

function min_coface(D, T, i, j)
    L = D[i, j]
    N = size(D, 1)
    best_key = Int64(-1); best_d = Inf; best_s = 0
    @inbounds for k in 1:N
        (k == i || k == j) && continue
        dik = D[i, k]; djk = D[j, k]
        (dik > T || djk > T) && continue
        dm = max(L, dik, djk)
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

function barcode(D::Matrix{Float64}, T::Float64, p::Int)
    N = size(D, 1)
    I = Int[]; J = Int[]; Ls = Float64[]
    @inbounds for j in 1:N, i in 1:j-1
        if D[i, j] <= T
            push!(I, i); push!(J, j); push!(Ls, D[i, j])
        end
    end
    keys = [Int64(binomial(Int64(J[e] - 1), 2) + I[e] - 1) for e in eachindex(I)]
    order = sortperm(collect(zip(Ls, keys)))
    # Degree zero: Kruskal; merging edges are cleared.
    parent = collect(1:N)
    cleared = falses(length(I))
    for e in order
        a = uf_find!(parent, I[e]); b = uf_find!(parent, J[e])
        if a != b
            parent[max(a, b)] = min(a, b)
            cleared[e] = true
        end
    end
    pivots = Dict{Int64,Tuple{Int,Int}}()         # triangle key => (column edge, coefficient)
    V = Dict{Int,Vector{Tuple{Int,Int}}}()        # column edge => reduction column (edge, coefficient)
    bars = Tuple{Float64,Float64}[]
    for e in Iterators.reverse(order)
        cleared[e] && continue
        # Fast path: the pivot of the unreduced coboundary, found by a scan; if it is not claimed the column is reduced.
        pk0, pd0, s0 = min_coface(D, T, I[e], J[e])
        if pk0 < 0
            push!(bars, (Ls[e], Inf))
            continue
        end
        if !haskey(pivots, pk0)
            pivots[pk0] = (e, mod(s0, p))
            V[e] = [(e, 1)]
            if pd0 > Ls[e]
                push!(bars, (Ls[e], pd0))
            end
            continue
        end
        acc = Dict{Int64,Int}(); diam = Dict{Int64,Float64}()
        add_coboundary!(acc, diam, D, T, I[e], J[e], 1, p)
        col = Dict{Int,Int}(e => 1)
        while true
            if isempty(acc)
                push!(bars, (Ls[e], Inf))
                break
            end
            pk, pd = pivot_of(acc, diam)
            if haskey(pivots, pk)
                e2, c2 = pivots[pk]
                factor = mod(-acc[pk] * inv_mod(c2, p), p)
                for (f, cf) in V[e2]
                    add_coboundary!(acc, diam, D, T, I[f], J[f], mod(factor * cf, p), p)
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
                if pd > Ls[e]
                    push!(bars, (Ls[e], pd))
                end
                break
            end
        end
    end
    return bars, length(I), count(cleared)
end

# ---------------------------------------------------------------------------
# Cocycle births
# ---------------------------------------------------------------------------

function integer_cochain(phase::Vector{Float64}, i::Int, j::Int)
    delta = phase[j] - phase[i]
    theta = delta - round(delta)            # in [-1/2, 1/2]
    if theta == -0.5
        theta = 0.5
    end
    return Int(round(theta - delta))       # integer
end

function segment_births(D, phase, start::Int, len::Int, tmax::Float64)
    idx = start:(start + len - 1)
    I = Int[]; J = Int[]; Ls = Float64[]
    @inbounds for b in 1:len, a in 1:b-1
        i = idx[a]; j = idx[b]
        d = D[i, j]
        if d <= tmax
            push!(I, a); push!(J, b); push!(Ls, d)
        end
    end
    order = sortperm(Ls)
    parent = collect(1:len)
    pot = zeros(Int, len)                   # potential relative to the parent
    g = 0
    b2 = Inf; b3 = Inf
    scanned = 0
    function find_pot!(x)
        # returns (root, potential of x relative to root), with path compression
        path = Int[]
        while parent[x] != x
            push!(path, x); x = parent[x]
        end
        root = x
        # accumulate from the top
        acc = 0
        for y in Iterators.reverse(path)
            acc += pot[y]
            pot[y] = acc
            parent[y] = root
        end
        return root
    end
    for e in order
        scanned += 1
        a = I[e]; b = J[e]
        n = integer_cochain(phase, idx[a], idx[b])
        ra = find_pot!(a); rb = find_pot!(b)
        pa = ra == a ? 0 : pot[a]; pb = rb == b ? 0 : pot[b]
        if ra != rb
            # potential(b) should equal potential(a) + n: attach rb under ra
            parent[rb] = ra
            pot[rb] = pa + n - pb
        else
            s = pa + n - pb
            if s != 0
                g = gcd(g, s)
                if b2 == Inf && isodd(g)
                    b2 = Ls[e]
                end
                if b3 == Inf && mod(g, 3) != 0
                    b3 = Ls[e]
                end
                if g == 1
                    break
                end
            end
        end
    end
    return b2, b3, g, scanned
end

# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

function run_job(fields)
    mode = fields[1]
    X = readdlm(fields[2], ' ', Float64)
    D = distance_matrix(X, fields[3])
    t0 = time()
    if mode == "barcode"
        T = parse(Float64, fields[4]); p = parse(Int, fields[5]); out = fields[6]
        bars, n_edges, n_cleared = barcode(D, T, p)
        open(out * ".tmp", "w") do io
            println(io, "birth,death")
            for (b, d) in sort(bars)
                println(io, repr(b), ",", repr(d))
            end
        end
        mv(out * ".tmp", out; force=false)
        println("barcode $(fields[2]) metric=$(fields[3]) T=$T p=$p edges=$n_edges cleared=$n_cleared bars=$(length(bars)) seconds=$(round(time() - t0, digits=1))")
    elseif mode == "births"
        phase = vec(readdlm(fields[4], ' ', Float64))
        segs = readdlm(fields[5], ',', Int)
        tmax = parse(Float64, fields[6]); out = fields[7]
        open(out * ".tmp", "w") do io
            println(io, "start,length,birth_F2,birth_F3,gcd,edges_scanned")
            for r in 1:size(segs, 1)
                s, l = segs[r, 1], segs[r, 2]
                b2, b3, g, sc = segment_births(D, phase, s, l, tmax)
                println(io, s, ",", l, ",", repr(b2), ",", repr(b3), ",", g, ",", sc)
            end
        end
        mv(out * ".tmp", out; force=false)
        println("births $(fields[2]) metric=$(fields[3]) tmax=$tmax segments=$(size(segs, 1)) seconds=$(round(time() - t0, digits=1))")
    else
        error("unknown mode $mode")
    end
    flush(stdout)
end

function main(args)
    if args[1] == "batch"
        for line in eachline(args[2])
            isempty(strip(line)) && continue
            fields = split(line, '\t')
            if isfile(fields[end])
                println("exists, skipped: $(fields[end])"); flush(stdout)
                continue
            end
            run_job(fields)
        end
    else
        run_job(args)
    end
end

main(ARGS)
