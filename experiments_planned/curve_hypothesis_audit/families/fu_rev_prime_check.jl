# Review of task oddprime (2026-11-18): an independent recomputation, written from scratch.
#
# Rules, fixed before any rank was computed:
# - Runs, thresholds t (package threshold, offset radius r = t/2): rimless wheel, finite differences and
#   vector field, t = 0.275; compass gait phi = 0.07, finite differences t = 0.435, vector field t = 0.28.
#   Extra radius 0.05 for the two compass lifts (below the bound, only to check the field dependence claimed there).
# - Lift: positions and tangents of the stored files (rows = samples, space delimited), tangents divided by their
#   Euclidean norm, stride 1. d_C(i, j) = max(|x_i - x_j|_2, C |u_i - u_j|_2) with C = boxsize * sb_radius = 0.3.
#   Bound h = max over consecutive pairs of d_C (computed here, compared with the T1 value).
# - Y: boxes round(x / 0.3) and round(sb_radius * u / |u|_inf) of every sample (computed here, compared with the
#   package's carrier boxes). Nerve: boxes at Chebyshev distance 1, with all 3-cliques. beta_1(Y; F_p) =
#   E - V + c - rank_p(d_2), computed here by sparse elimination mod p. The integer cocycle h1 is taken from
#   the package (it defines the annotation).
# - Edge annotation a(i, j), i < j: corrected map (positions divided by boxsize in the branch of box distance >= 2,
#   package edge_boxes_sphere_bundle and induced_one_chain), then h1 * chain over Z. The literal map
#   (package map_edge_to_cubes) is computed as well, for comparison.
# - Segment (L, s): samples s, ..., s + L - 1 with the stored starts. Mode curve: every consecutive edge plus every
#   other pair with d_C <= t. Mode cloud: every pair with d_C <= t. With beta_1 = 1 the image of H_1 of the segment
#   graph in H_1(Y; Z) = Z is g Z, g the gcd of the cycle values of the fundamental cycles of a spanning forest
#   (weighted union-find with integer potentials). Rank over F_p is 1 iff g mod p != 0.
# - 95-percent onset: smallest length with at least 95 percent of its segments at rank one.
#
# Usage: julia --project=<period_doubling/julia> fu_rev_prime_check.jl OUTDIR
using CyclingSignatures
using DelimitedFiles, LinearAlgebra, SparseArrays, Printf
const CS = CyclingSignatures

const CODE = "/home/bernardo/Work/Projects/hybrid-cycling-signatures/code"
const CAS = CODE * "/chyll_v2/cycling_signature/data/compass_gait_phi007"
const RIM = CODE * "/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/followup_2026-11-18/rimless_above_bound"

function runs()
    R = Dict{String,Any}()
    for src in ("diff", "vfield")
        base = "continuous_lift_chyll_v2_phaseB" * (src == "vfield" ? "_vfield" : "")
        d = "$RIM/$base"
        R["rimless_$src"] = (pos="$d/$(base)_positions.csv", tan="$d/$(base)_tangents.csv",
            starts="$d/subsegments_$(base)_segment_starts.csv", heat1="$d/subsegments_$(base)_rank_heatmap_rank1.csv",
            radii=[0.275])
        mid = src == "diff" ? "" : "_vfield"
        R["compass_$src"] = (pos="$CAS/continuous_lift_chyll_v2_compass$(mid)_positions.csv",
            tan="$CAS/continuous_lift_chyll_v2_compass$(mid)_tangents.csv",
            starts="$CAS/subsegments_chyll_v2_compass_phaseA$(mid)_segment_starts.csv",
            heat1="$CAS/subsegments_chyll_v2_compass_phaseA$(mid)_rank_heatmap_rank1.csv",
            radii=(src == "diff" ? [0.435, 0.05] : [0.28, 0.05]))
    end
    return R
end

dC(x, u, i, j, C) = max(norm(x[:, i] .- x[:, j]), C * norm(u[:, i] .- u[:, j]))

function mybox(xi, ui, boxsize, sbr)
    vcat(round.(Int, xi ./ boxsize), round.(Int, sbr .* ui ./ norm(ui, Inf)))
end

# rank mod p of a sparse 0/+-1 matrix given by columns (lists of (row, coeff))
function rank_modp(cols::Vector{Vector{Tuple{Int,Int}}}, p::Int)
    pivots = Dict{Int,Dict{Int,Int}}()  # pivot row (max row index) -> reduced column
    rk = 0
    for c in cols
        v = Dict{Int,Int}()
        for (r, a) in c
            v[r] = mod(get(v, r, 0) + a, p)
        end
        filter!(kv -> kv[2] != 0, v)
        while !isempty(v)
            piv = maximum(keys(v))
            if haskey(pivots, piv)
                w = pivots[piv]
                f = mod(v[piv] * invmod(w[piv], p), p)
                for (r, a) in w
                    v[r] = mod(get(v, r, 0) - f * a, p)
                end
                filter!(kv -> kv[2] != 0, v)
            else
                pivots[piv] = v
                rk += 1
                break
            end
        end
    end
    return rk
end

function nerve_betti(B::Matrix{Int}, primes)
    V = size(B, 2)
    cheb(a, b) = maximum(abs.(B[:, a] .- B[:, b]))
    adj = [Int[] for _ in 1:V]
    edges = Tuple{Int,Int}[]
    for a in 1:V, b in a+1:V
        if cheb(a, b) == 1
            push!(edges, (a, b)); push!(adj[a], b); push!(adj[b], a)
        end
    end
    eidx = Dict(e => k for (k, e) in enumerate(edges))
    tris = Vector{Tuple{Int,Int}}[]
    for (a, b) in edges, c in adj[b]
        c > b || continue
        haskey(eidx, (a, c)) || continue
        # boundary of [a,b,c] = [b,c] - [a,c] + [a,b]
        push!(tris, [(eidx[(b, c)], 1), (eidx[(a, c)], -1), (eidx[(a, b)], 1)])
    end
    # components
    comp = collect(1:V)
    fnd(x) = comp[x] == x ? x : (comp[x] = fnd(comp[x]))
    for (a, b) in edges
        ra, rb = fnd(a), fnd(b); ra != rb && (comp[ra] = rb)
    end
    ncomp = length(unique(fnd.(1:V)))
    out = Dict{Int,Int}()
    for p in primes
        out[p] = length(edges) - (V - ncomp) - rank_modp(tris, p)
    end
    return (V=V, E=length(edges), T=length(tris), c=ncomp, betti=out)
end

# corrected chain: my implementation of the unit fix in the branch of box distance >= 2
function chain_corrected(cs, car, p, q, d)
    b1 = mybox(p[1:d], p[d+1:end], cs.boxsize, cs.sb_radius)
    b2 = mybox(q[1:d], q[d+1:end], cs.boxsize, cs.sb_radius)
    dist = maximum(abs.(b1 .- b2))
    eb = dist == 0 ? [b1] : dist == 1 ? [b1, b2] :
        CS.edge_boxes_sphere_bundle(p[1:d] ./ cs.boxsize, q[1:d] ./ cs.boxsize,
                                    normalize(p[d+1:end], Inf), normalize(q[d+1:end], Inf), cs.sb_radius)
    return CS.induced_one_chain(car, eb), dist
end

# gcd of the cycle values of the graph on vertices lo:hi with the given edges (i, j, a), weighted union-find
function segment_gcd(lo, hi, EI, EJ, EA, sel)
    n = hi - lo + 1
    par = collect(1:n); pot = zeros(Int, n)   # pot[v] = phi(v) - phi(par[v])
    function find(v)
        if par[v] == v
            return v, 0
        end
        r, pr = find(par[v])
        pot[v] += pr; par[v] = r
        return r, pot[v]
    end
    g = 0
    for e in sel
        i = EI[e] - lo + 1; j = EJ[e] - lo + 1
        (ri, pi) = find(i); (rj, pj) = find(j)
        # want phi(j) - phi(i) = a along tree edges
        if ri == rj
            g = gcd(g, pi + EA[e] - pj)
        else
            par[rj] = ri; pot[rj] = pi + EA[e] - pj
        end
    end
    return abs(g)
end

function main(outdir)
    mkdir(outdir) # refuses an existing folder
    R = runs()
    primes = [2, 3, 43]
    summary = open(joinpath(outdir, "check_summary.txt"), "w")
    counts = open(joinpath(outdir, "counts_by_length.csv"), "w")
    println(counts, "run,radius,mode,map,field,segment_length,n_segments,rank1")
    gfile = open(joinpath(outdir, "gcd_distribution.csv"), "w")
    println(gfile, "run,radius,mode,map,g,n_segments")
    for name in ("rimless_diff", "rimless_vfield", "compass_diff", "compass_vfield")
        r = R[name]
        X = Matrix(transpose(readdlm(r.pos, ' ', Float64)))
        U = Matrix(transpose(readdlm(r.tan, ' ', Float64)))
        for k in 1:size(U, 2); U[:, k] ./= norm(U[:, k]); end
        d, N = size(X)
        h = maximum(dC(X, U, k, k + 1, 0.3) for k in 1:N-1)
        kmax = argmax([dC(X, U, k, k + 1, 0.3) for k in 1:N-1])
        # my boxes vs the package's
        B = reduce(hcat, unique([mybox(X[:, k], U[:, k], 0.3, 1) for k in 1:N]))
        B = B[:, sortperm(collect(eachcol(B)))]
        ts = utb_trajectory_space_from_trajectory(X, U, 0.3, 1)
        cs = get_comparison_space(ts); car = CS.carrier(cs)
        same_boxes = size(B) == size(car.pts) && B == car.pts
        beta_pkg = size(car.h1, 1)
        nb = nerve_betti(B, [2, 3, 43, 1000003])
        same_nerve = nb.E == length(car.cplx.cells[1]) && nb.T == length(get(car.cplx.cells, 2, []))
        @printf(summary, "%s: N=%d d=%d h=%.6f (h/2=%.6f) at pair %d; boxes %d (equal to package carrier: %s); nerve E=%d T=%d c=%d (sizes equal to package: %s); package size(h1,1)=%d; beta_1 over F_2,F_3,F_43,F_1000003 = %d,%d,%d,%d\n",
            name, N, d, h, h / 2, kmax, nb.V, same_boxes, nb.E, nb.T, nb.c, same_nerve, beta_pkg,
            nb.betti[2], nb.betti[3], nb.betti[43], nb.betti[1000003])
        beta_pkg == 1 || error("beta_1 != 1, the gcd rule does not apply")
        M = vcat(X, U)
        rmax = maximum(r.radii)
        EI = Int[]; EJ = Int[]; EL = Float64[]; EAc = Int[]; EAl = Int[]; nsb = 0; ndiff = 0
        for j in 1:N, i in 1:j-1
            dij = dC(X, U, i, j, 0.3)
            (j == i + 1 || dij <= rmax) || continue
            p = M[:, i]; q = M[:, j]
            chc, dist = chain_corrected(cs, car, p, q, d)
            ac = Int((car.h1 * chc)[1])
            al = Int((CS.annotate_chain(car, CS.map_edge_to_cubes(cs, p, q)))[1])
            dist >= 2 && (nsb += 1)
            ac != al && (ndiff += 1)
            push!(EI, i); push!(EJ, j); push!(EL, dij); push!(EAc, ac); push!(EAl, al)
        end
        @printf(summary, "  edges mapped (consecutive or d_C <= %.3f): %d, box distance >= 2: %d, corrected and literal annotation differ: %d\n",
            rmax, length(EI), nsb, ndiff)
        # stored starts
        S = readdlm(r.starts, ',', Int; skipstart=1)
        lens = sort(unique(S[:, 1]))
        H = readdlm(r.heat1, ',', Float64; skipstart=1)
        hdr = split(readline(r.heat1), ",")[2:end]
        order = sortperm(EI)
        for rad in r.radii, mode in ("curve", "cloud"), (mapname, EA) in (("corrected", EAc), ("literal", EAl))
            gcount = Dict{Int,Int}()
            cnt = Dict((p, L) => 0 for p in primes, L in lens)
            nL = Dict(L => 0 for L in lens)
            for row in eachrow(S)
                L, s = row[1], row[3]
                lo, hi = s, s + L - 1
                sel = [e for e in order if EI[e] >= lo && EJ[e] <= hi &&
                       ((mode == "curve" && EJ[e] == EI[e] + 1) || EL[e] <= rad)]
                g = segment_gcd(lo, hi, EI, EJ, EA, sel)
                gcount[g] = get(gcount, g, 0) + 1
                nL[L] += 1
                for p in primes
                    g % p != 0 && (cnt[(p, L)] += 1)
                end
            end
            for (g, n) in sort(collect(gcount))
                println(gfile, "$name,$rad,$mode,$mapname,$g,$n")
            end
            for p in primes, L in lens
                println(counts, "$name,$rad,$mode,$mapname,F_$p,$L,$(nL[L]),$(cnt[(p, L)])")
            end
            # stored heatmap row at rad (F_2 package, mode curve)
            irow = findfirst(x -> abs(x - rad) < 1e-9, H[:, 1])
            stored = irow === nothing ? nothing : [Int(H[irow, 1 + findfirst(==(string(L)), hdr)]) for L in lens]
            for p in primes
                v = [cnt[(p, L)] for L in lens]
                onset = findfirst(k -> v[k] >= 0.95 * nL[lens[k]], 1:length(lens))
                match = (p == 2 && mode == "curve" && stored !== nothing) ? string(v == stored) : "n/a"
                @printf(summary, "  t=%.3f %s %s F_%d: total %d, onset %s, equal to stored F_2 heatmap: %s\n",
                    rad, mode, mapname, p, sum(v), onset === nothing ? "none" : string(lens[onset]), match)
            end
            @printf(summary, "  t=%.3f %s %s gcd distribution: %s\n", rad, mode, mapname, string(sort(collect(gcount))))
            flush(summary)
        end
    end
    close(summary); close(counts); close(gfile)
end

main(ARGS[1])
