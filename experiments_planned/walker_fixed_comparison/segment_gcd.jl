# Step 3 of the walker fixed-comparison experiment: for every segment, the gcd g(t) of the degrees of f on the
# cycles of the graph G_t(P) (edges of d_C-length <= t between samples of the segment), as a step function of t.
#
# Usage (single-threaded):
#   julia segment_gcd.jl <points.csv> <npos> <C> <f.csv> <segments.csv> <tmax> <out.csv>
# points.csv: space-delimited rows (positions, unit directions) of the stored lift. f.csv: one value of the phase
# function f in [0, 1) per row. segments.csv: comma-separated rows start (1-based), length, no header.
# The integer cochain of an edge (i, j) is n = theta - (f_j - f_i), theta the principal value in (-1/2, 1/2] of
# f_j - f_i, so the degree of f on a cycle is its sum of n. Edges enter in increasing length (ties by index);
# a union-find with integer potentials gives the cycle sums of the non-tree edges, whose gcd is the gcd of all
# cycle degrees. Output rows: start, length, changes, with changes "t1:g1;t2:g2;..." the thresholds at which g
# changes and its new value (g = 0 before the first entry), or "" if g stays 0 up to tmax.

using DelimitedFiles

function main(args)
    path, npos, C, fpath, spath, tmax, out = args[1], parse(Int, args[2]), parse(Float64, args[3]), args[4], args[5],
        parse(Float64, args[6]), args[7]
    isfile(out) && (println("exists, skipped: $out"); return)
    X = readdlm(path, ' ', Float64)
    f = vec(readdlm(fpath, ' ', Float64))
    segs = readdlm(spath, ',', Int)
    N = size(X, 1)
    Xt = permutedims(X)
    D = zeros(N, N)
    @inbounds for j in 1:N, i in 1:j-1
        sp = 0.0; su = 0.0
        for k in 1:npos
            d = Xt[k, i] - Xt[k, j]; sp += d * d
        end
        for k in npos+1:2npos
            d = Xt[k, i] - Xt[k, j]; su += d * d
        end
        D[i, j] = D[j, i] = max(sqrt(sp), C * sqrt(su))
    end
    function cochain(i, j)
        delta = f[j] - f[i]
        theta = delta - round(delta)
        theta == -0.5 && (theta = 0.5)
        return Int(round(theta - delta))
    end
    t0 = time()
    open(out * ".tmp", "w") do io
        println(io, "start,length,changes")
        for r in 1:size(segs, 1)
            s, l = segs[r, 1], segs[r, 2]
            idx = s:(s + l - 1)
            I = Int[]; J = Int[]; Ls = Float64[]
            @inbounds for b in 1:l, a in 1:b-1
                d = D[idx[a], idx[b]]
                if d <= tmax
                    push!(I, a); push!(J, b); push!(Ls, d)
                end
            end
            order = sortperm(collect(zip(Ls, I, J)))
            parent = collect(1:l)
            pot = zeros(Int, l)
            function find!(x)
                path = Int[]
                while parent[x] != x
                    push!(path, x); x = parent[x]
                end
                root = x
                acc = 0
                for y in Iterators.reverse(path)
                    acc += pot[y]
                    pot[y] = acc
                    parent[y] = root
                end
                return root
            end
            g = 0
            changes = String[]
            for e in order
                a = I[e]; b = J[e]
                n = cochain(idx[a], idx[b])
                ra = find!(a); rb = find!(b)
                pa = ra == a ? 0 : pot[a]; pb = rb == b ? 0 : pot[b]
                if ra != rb
                    parent[rb] = ra
                    pot[rb] = pa + n - pb
                else
                    sc = pa + n - pb
                    if sc != 0
                        g2 = gcd(g, sc)
                        if g2 != g
                            g = g2
                            push!(changes, string(repr(Ls[e]), ":", g))
                            g == 1 && break
                        end
                    end
                end
            end
            println(io, s, ",", l, ",", join(changes, ";"))
        end
    end
    mv(out * ".tmp", out; force=false)
    println("segment_gcd $path segments=$(size(segs,1)) tmax=$tmax seconds=$(round(time()-t0, digits=1))")
end

main(ARGS)
