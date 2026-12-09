#!/usr/bin/env julia
#
# Example 3 larger-cover check (decision 10 of 2026-11-18). Mode cloud of T3 in a comparison space
# whose positional box size is larger than the stored one, with the stored metric d_C kept fixed.
#
# The trajectory space is
#   utb_trajectory_space_from_trajectory(X, TX, boxsize, sb_radius; metric=DynamicDistance(d, C),
#                                        flt_max_heuristic=edge_max)
# after the stride, with C the stored C (not boxsize * sb_radius) and sb_radius an integer, so the
# direction boxes are those of the stored runs and only the positional boxes grow.
#
# Every pair (i, j), i < j, j - i <= W - 1 (W = the largest stored segment length), with
# d_C(p_i, p_j) <= edge_max is listed (consecutive pairs always) and sent to Y by the literal map
# (the package's map_edge_to_cubes) and the corrected map (cha_common.jl, edge_boxes_corrected),
# then annotated with the integer cohomology basis of Y and reduced mod p. For one stored segment
# s:s+L-1 the edges inside it are sorted by d_C and added in that order to a union-find with
# potentials in F_p^beta; an edge inside a component closes a cycle whose value is
# P(i) + a(i, j) - P(j), and the rank at t is the rank of the span of the values of the edges with
# d_C <= t (mode cloud: no curve hypothesis). Births are recorded up to edge_max, so the ranks are
# exact on the whole grid. Unlike E5_signature_modes_window.jl, the edges of a segment are gathered
# from a row-compressed list and sorted per segment, which keeps memory and time small at large
# edge_max; the filtration and the rank computation are the same.
#
# julia --project=<code>/period_doubling/julia dec_cover_ex3_larger_cover.jl --positions P --tangents T \
#   --stride s --C c --boxsize b --sb-radius 1 --grid-step g --grid-max G --h-expected h \
#   --report-thresholds t1,t2,t3 --starts S.csv --edges E.csv --fields 3,2 \
#   [--package-check 12] [--tri-samples 1000] [--lengths ...] [--max-runs n] --out-dir DIR --label L

include(joinpath(@__DIR__, "..", "cha_common.jl"))
using Random
using SparseArrays

mutable struct Basis
    vecs::Vector{Vector{Int}}
    piv::Vector{Int}
end
Basis() = Basis(Vector{Int}[], Int[])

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
    inv = invmod(mod(c[q], p), p)
    for t in eachindex(c)
        c[t] = mod(c[t] * inv, p)
    end
    push!(B.vecs, copy(c)); push!(B.piv, q)
    return true
end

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

function find!(U::DSU, v::Int, pv::Vector{Int}, p::Int, stack::Vector{Int})
    empty!(stack)
    x = v
    while U.parent[x] != x
        push!(stack, x)
        x = U.parent[x]
    end
    root = x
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
    fill!(pv, 0)
    if v != root
        @inbounds for t in axes(U.off, 1); pv[t] = U.off[t, v]; end
    end
    return root
end

"""Rank mod p of the rows of an integer matrix."""
function rank_mod_p(H, p)
    B = Basis()
    for r in eachrow(Matrix(H))
        add_if_independent!(B, [mod(Int(x), p) for x in r], p)
    end
    return length(B.vecs)
end

"""Births (cloud mode) of one segment over F_p, given the segment's edge indices sorted by length."""
function segment_births!(U, A, mapped, I, J, Lv, idx, a, b, beta, p, rec_t, pv1, pv2, stack, c)
    reset!(U, a, b)
    B = Basis(); bl = Float64[]
    comps = b - a + 1
    rec = fill(-1, length(rec_t)); ri = 1
    for e in idx
        f = Lv[e]
        while ri <= length(rec_t) && f > rec_t[ri]
            rec[ri] = comps; ri += 1
        end
        mapped[e] || continue
        i = Int(I[e]); j = Int(J[e])
        r1 = find!(U, i, pv1, p, stack)
        r2 = find!(U, j, pv2, p, stack)
        if r1 != r2
            if U.size[r1] >= U.size[r2]
                for t in 1:beta; U.off[t, r2] = mod(pv1[t] + A[t, e] - pv2[t], p); end
                U.parent[r2] = r1; U.size[r1] += U.size[r2]
            else
                for t in 1:beta; U.off[t, r1] = mod(pv2[t] - A[t, e] - pv1[t], p); end
                U.parent[r1] = r2; U.size[r2] += U.size[r1]
            end
            comps -= 1
        elseif length(B.vecs) < beta
            for t in 1:beta; c[t] = mod(pv1[t] + A[t, e] - pv2[t], p); end
            add_if_independent!(B, c, p) && push!(bl, f)
        end
        if length(B.vecs) == beta && comps == 1
            break
        end
    end
    while ri <= length(rec_t)
        rec[ri] = comps; ri += 1
    end
    return bl, rec
end

function main(args)
    o = parse_cli(args, Dict(
        "positions" => "", "tangents" => "", "stride" => "1", "C" => "", "boxsize" => "", "sb-radius" => "1",
        "grid-step" => "", "grid-max" => "", "h-expected" => "", "report-thresholds" => "", "starts" => "",
        "edges" => "", "fields" => "3,2", "package-check" => "12", "tri-samples" => "1000", "lengths" => "",
        "max-runs" => "", "seed" => "20261118", "out-dir" => "", "label" => ""))
    out = o["out-dir"]; isempty(out) && error("--out-dir is required")
    if isdir(out) && !isempty(readdir(out))
        error("--out-dir $out exists and is not empty")
    end
    mkpath(out)
    T = Dict{String,Float64}()
    stride = parse(Int, o["stride"])
    C = parse(Float64, o["C"])
    boxsize = parse(Float64, o["boxsize"])
    sb_radius = parse(Int, o["sb-radius"])          # integer, as in the stored runs
    step = parse(Float64, o["grid-step"]); gmax = parse(Float64, o["grid-max"])
    grid = [round(k * step, digits=10) for k in 0:round(Int, gmax / step)]
    grid = filter(<=(gmax + 1e-12), grid)
    edge_max = maximum(grid)
    rep = parse_floats(o["report-thresholds"])
    all(in(grid), rep) || error("report thresholds must lie on the grid")
    fields = parse.(Int, split(o["fields"], ","))
    all(CS.is_prime, fields) || error("--fields must be primes")

    t0 = time()
    X, TX = load_lift(o["positions"], o["tangents"], stride)
    d, N = size(X)
    T["load"] = time() - t0

    t0 = time()
    metric_in = CS.DynamicDistance(d, C)
    ts = utb_trajectory_space_from_trajectory(X, TX, boxsize, sb_radius; metric=metric_in, flt_max_heuristic=edge_max)
    cs = get_comparison_space(ts); car = CS.carrier(cs); metric = get_metric(ts)
    metric === metric_in || error("metric keyword not honored")
    metric.c == C || error("metric C mismatch")
    cs.boxsize == boxsize || error("boxsize mismatch")
    (cs.sb_radius isa Integer && cs.sb_radius == sb_radius) || error("sb_radius is not the integer $sb_radius")
    beta = betti_1(ts)
    M = get_trajectory(ts).trajectory
    T["build_trajectory_space"] = time() - t0
    h1rank = Dict(p => rank_mod_p(car.h1, p) for p in fields)
    println("N=$N d=$d stride=$stride C=$(metric.c) boxsize=$(cs.boxsize) sb_radius=$(cs.sb_radius) ($(typeof(cs.sb_radius))) beta1(Y)=$beta boxes=$(size(car.pts, 2)) rank of h1 mod p: $h1rank")
    beta == 0 && @warn "beta1(Y) = 0: every rank is 0"
    beta != 1 && @warn "beta1(Y) = $beta != 1"

    # consecutive distances and the bound h
    ne = N - 1
    cons = [metric(@view(M[:, k]), @view(M[:, k+1])) for k in 1:ne]
    h, kh = findmax(cons)
    cls, sub = read_edge_classes(o["edges"], ne)
    hexp = isempty(o["h-expected"]) ? NaN : parse(Float64, o["h-expected"])
    isnan(hexp) || abs(h - hexp) <= 1e-9 || error("h = $h differs from the expected $hexp")
    println("bound h = $h (edge $kh, class $(cls[kh]) $(sub[kh])); thresholds above h on the grid start at $(grid[findfirst(>(h), grid)])")

    # ---------------- row-compressed windowed edge list ----------------
    lens_all, starts_all = read_segment_starts(o["starts"])
    W = maximum(lens_all)
    t0 = time()
    rowptr = zeros(Int, N + 1); rowptr[1] = 1
    I = Int32[]; J = Int32[]; Lv = Float64[]
    for i in 1:N
        for j in i+1:min(N, i + W - 1)
            dij = j == i + 1 ? cons[i] : metric(@view(M[:, i]), @view(M[:, j]))
            if j == i + 1 || dij <= edge_max
                push!(I, i); push!(J, j); push!(Lv, dij)
            end
        end
        rowptr[i+1] = length(J) + 1
    end
    nE = length(J)
    T["edge_list"] = time() - t0
    println("window W = $W; edges: $ne consecutive + $(nE - ne) other pairs with d_C <= $edge_max ($(round(T["edge_list"], digits=1)) s)")
    flush(stdout)

    # ---------------- edge maps ----------------
    t0 = time()
    Araw = Dict(:literal => zeros(Int32, beta, nE), :corrected => zeros(Int32, beta, nE))
    mapped = Dict(:literal => trues(nE), :corrected => trues(nE))
    nsb = 0
    sb_idx = Int[]
    for e in 1:nE
        p = M[:, I[e]]; q = M[:, J[e]]
        bd = maximum(abs.(sb_box(cs, p) .- sb_box(cs, q)))
        try
            a = CS.annotate_chain(car, CS.map_edge_to_cubes(cs, p, q))
            for t in 1:beta; Araw[:literal][t, e] = Int32(a[t]); end
        catch
            mapped[:literal][e] = false
        end
        if bd <= 1
            Araw[:corrected][:, e] .= Araw[:literal][:, e]; mapped[:corrected][e] = mapped[:literal][e]
        else
            nsb += 1; push!(sb_idx, e)
            try
                a = CS.annotate_chain(car, edge_chain(cs, p, q, :corrected))
                for t in 1:beta; Araw[:corrected][t, e] = Int32(a[t]); end
            catch
                mapped[:corrected][e] = false
            end
        end
        if e % 500000 == 0
            println("  mapped $e / $nE edges ($(round(time() - t0, digits=1)) s)"); flush(stdout)
        end
    end
    T["edge_mapping"] = time() - t0
    n_unmapped = Dict(string(m) => count(!, mapped[m]) for m in (:literal, :corrected))
    n_diff_Z = count(e -> Araw[:literal][:, e] != Araw[:corrected][:, e], 1:nE)
    n_diff_p = Dict(p => count(e -> mod.(Araw[:literal][:, e], p) != mod.(Araw[:corrected][:, e], p), 1:nE) for p in fields)
    # boundary of the chains on a sample of the edges of box distance >= 2
    rng = MersenneTwister(parse(Int, o["seed"]))
    samp = isempty(sb_idx) ? Int[] : sb_idx[randperm(rng, length(sb_idx))[1:min(3000, length(sb_idx))]]
    bnd_ok = Dict(m => count(e -> begin
            p = M[:, I[e]]; q = M[:, J[e]]
            try
                ch = m === :literal ? CS.map_edge_to_cubes(cs, p, q) : edge_chain(cs, p, q, :corrected)
                chain_has_endpoint_boundary(cs, car, p, q, ch)
            catch
                false
            end
        end, samp) for m in (:literal, :corrected))
    println("edges in the branch of box distance >= 2: $nsb of $nE; sampled $(length(samp)): chain is a path between the endpoint boxes: literal $(bnd_ok[:literal]), corrected $(bnd_ok[:corrected])")
    println("unmapped edges: $n_unmapped; annotation differs between maps: $n_diff_Z over Z, $n_diff_p mod p")
    flush(stdout)

    # ---------------- triangles ----------------
    function find_edge(i, j)
        i < j || ((i, j) = (j, i))
        r = rowptr[i]:rowptr[i+1]-1
        k = searchsortedfirst(view(J, r), j)
        (k <= length(r) && J[r[k]] == j) ? r[k] : 0
    end
    ntri = parse(Int, o["tri-samples"])
    tri_rows = Any[]
    open(joinpath(out, "triangles.csv"), "w") do io
        println(io, "threshold,offset_radius,map,field,n_sampled,n_nonzero_boundary")
        for t in rep
            tris = NTuple{3,Int}[]; attempts = 0
            while length(tris) < ntri && attempts < 50 * ntri
                attempts += 1
                i = rand(rng, 1:N)
                r = rowptr[i]:rowptr[i+1]-1
                nb = [Int(J[k]) for k in r if Lv[k] <= t]
                length(nb) < 2 && continue
                j, k = sort(nb[randperm(rng, length(nb))[1:2]])
                ejk = find_edge(j, k)
                (ejk != 0 && Lv[ejk] <= t) || continue
                push!(tris, (i, j, k))
            end
            for m in (:literal, :corrected), p in fields
                A = Araw[m]; nz = 0; ns = 0
                for (a, b, c3) in tris
                    eab = find_edge(a, b); ebc = find_edge(b, c3); eac = find_edge(a, c3)
                    (mapped[m][eab] && mapped[m][ebc] && mapped[m][eac]) || continue
                    ns += 1
                    any(s -> mod(A[s, ebc] - A[s, eac] + A[s, eab], p) != 0, 1:beta) && (nz += 1)
                end
                println(io, "$t,$(t / 2),$m,$p,$ns,$nz")
                push!(tri_rows, Dict("threshold" => t, "map" => string(m), "field" => p, "n" => ns, "n_nonzero" => nz))
            end
        end
    end

    # ---------------- segments ----------------
    lens = lens_all; starts = starts_all
    if !isempty(o["lengths"])
        keepL = Set(parse.(Int, split(o["lengths"], ",")))
        lens = filter(in(keepL), lens)
    end
    maxruns = isempty(o["max-runs"]) ? typemax(Int) : parse(Int, o["max-runs"])
    variants = [(m, p) for m in (:corrected, :literal) for p in fields]
    vname(m, p) = "cloud_$(m)_F$(p)"
    births = Dict(vname(m, p) => Dict{Tuple{Int,Int},Vector{Float64}}() for (m, p) in variants)
    ncomp = Dict(vname(m, p) => Dict{Tuple{Int,Int},Vector{Int}}() for (m, p) in variants)
    Ared = Dict((m, p) => Int.(mod.(Araw[m], p)) for (m, p) in variants)
    U = DSU(N, beta)
    pv1 = zeros(Int, beta); pv2 = zeros(Int, beta); stack = Int[]; cvec = zeros(Int, beta)
    rr = sort(rep)
    t0 = time()
    idx = Int[]
    for L in lens
        for (run, s) in enumerate(starts[L])
            run > maxruns && break
            a = s; b = s + L - 1
            empty!(idx)
            for i in a:b-1
                for k in rowptr[i]:rowptr[i+1]-1
                    J[k] > b && break
                    push!(idx, k)
                end
            end
            sort!(idx, by=k -> Lv[k], alg=Base.Sort.DEFAULT_STABLE)
            for (m, p) in variants
                bl, rec = segment_births!(U, Ared[(m, p)], mapped[m], I, J, Lv, idx, a, b, beta, p, rr, pv1, pv2, stack, cvec)
                births[vname(m, p)][(L, run)] = bl
                ncomp[vname(m, p)][(L, run)] = rec
            end
        end
        println("  length $L done ($(round(time() - t0, digits=1)) s)"); flush(stdout)
    end
    T["segments"] = time() - t0

    nruns(L) = min(length(starts[L]), maxruns)
    max_rank = max(beta, 1)
    for (m, p) in variants
        v = vname(m, p); bd = births[v]; nc = ncomp[v]
        open(joinpath(out, "births_$(v).csv"), "w") do io
            println(io, "segment_length,run_index,start_index,rank_at_edge_max,births," * join(["n_components_t$(t)" for t in rr], ","))
            for L in lens, run in 1:nruns(L)
                println(io, "$L,$run,$(starts[L][run]),$(length(bd[(L, run)])),\"$(join(bd[(L, run)], ";"))\"," * join(nc[(L, run)], ","))
            end
        end
        for k in 0:max_rank
            open(joinpath(out, "rank_heatmap_$(v)_rank$(k).csv"), "w") do io
                println(io, "threshold," * join(lens, ","))
                for t in grid
                    cnt = [count(run -> count(<=(t), bd[(L, run)]) == k, 1:nruns(L)) for L in lens]
                    println(io, "$t," * join(cnt, ","))
                end
            end
        end
        open(joinpath(out, "rank_at_threshold_$(v).csv"), "w") do io
            println(io, "threshold,offset_radius,segment_length,n_segments," * join(["rank$(k)" for k in 0:max_rank], ",") * ",n_rank_ge1,mean_n_components")
            for (ri, t) in enumerate(rr), L in lens
                ks = [(L, run) for run in 1:nruns(L)]
                cnt = [count(kk -> count(<=(t), bd[kk]) == k, ks) for k in 0:max_rank]
                nge1 = count(kk -> count(<=(t), bd[kk]) >= 1, ks)
                mc = sum(kk -> nc[kk][ri], ks) / length(ks)
                println(io, "$t,$(t / 2),$L,$(length(ks))," * join(cnt, ",") * ",$nge1,$mc")
            end
        end
    end

    # ---------------- package check ----------------
    npc = parse(Int, o["package-check"])
    pkg = Dict{String,Any}()
    t0 = time()
    keys_all = [(L, run) for L in lens for run in 1:nruns(L)]
    for p in fields
        pick = keys_all[randperm(rng, length(keys_all))[1:min(npc, length(keys_all))]]
        rows = Any[]; neq = 0; ncmp = 0
        for (L, run) in pick
            s = starts[L][run]
            sig = cycling_signature(ts, s:(s+L-1), maximum(rr); field=CS.FF{p})
            pb = Float64.(sig.birth_vector)
            mine = births[vname(:literal, p)][(L, run)]
            # above h the package's cycles (consecutive edges at 0) give the graph of mode cloud
            ok = all(t -> count(<=(t), pb) == count(<=(t), mine), rr)
            ncmp += 1; ok && (neq += 1)
            push!(rows, Dict("length" => L, "run" => run, "start" => s, "package" => pb, "cloud_literal" => mine, "ranks_equal_at_report_thresholds" => ok))
        end
        pkg["F$(p)"] = Dict("n_checked" => ncmp, "n_equal" => neq, "rows" => rows)
        println("package check F_$p: $neq of $ncmp segments with equal ranks at $(rr)"); flush(stdout)
    end
    T["package_check"] = time() - t0

    # ---------------- summary ----------------
    head = Dict{String,Any}()
    for (m, p) in variants, t in rr
        v = vname(m, p); bd = births[v]
        cnt = [count(run -> count(<=(t), bd[(L, run)]) >= 1, 1:nruns(L)) for L in lens]
        n = [nruns(L) for L in lens]
        on = findfirst(i -> cnt[i] / n[i] >= 0.95, eachindex(lens))
        maxr = maximum(count(<=(t), bd[(L, run)]) for L in lens for run in 1:nruns(L))
        head["$(v)_t$(t)"] = Dict("threshold" => t, "offset_radius" => t / 2, "n_rank_ge1" => sum(cnt), "n_segments" => sum(n),
            "rank_ge1_by_length" => cnt, "onset95" => on === nothing ? nothing : lens[on],
            "final_fraction" => cnt[end] / n[end], "max_rank" => maxr)
    end
    same_maps = Dict("F$(p)" => all(births[vname(:literal, p)][k] == births[vname(:corrected, p)][k] for k in keys(births[vname(:literal, p)])) for p in fields)
    summary = Dict("label" => o["label"], "positions" => o["positions"], "tangents" => o["tangents"], "stride" => stride,
        "C" => metric.c, "boxsize" => cs.boxsize, "sb_radius" => cs.sb_radius, "beta1_Y" => beta, "n_boxes_Y" => size(car.pts, 2),
        "h1_rank_mod_p" => Dict("F$(p)" => h1rank[p] for p in fields),
        "n_samples" => N, "window" => W, "h" => h, "h_offset" => h / 2, "h_edge" => kh, "h_class" => "$(cls[kh]) $(sub[kh])",
        "grid_step" => step, "grid_max" => edge_max, "edge_max" => edge_max, "report_thresholds" => rr,
        "n_edges_consecutive" => ne, "n_edges_other" => nE - ne, "n_edges_box_distance_ge2" => nsb,
        "sampled_box_distance_ge2" => length(samp), "sampled_chain_is_path" => Dict(string(k) => v for (k, v) in bnd_ok),
        "n_unmapped_edges" => n_unmapped, "n_edges_annotation_differs_Z" => n_diff_Z,
        "n_edges_annotation_differs_mod_p" => Dict("F$(p)" => n_diff_p[p] for p in fields),
        "births_identical_between_maps" => same_maps,
        "lengths" => lens, "runs_per_length" => [nruns(L) for L in lens], "fields" => fields,
        "headline" => head, "triangles" => tri_rows, "package_check" => pkg, "timings_s" => T,
        "mode" => "cloud: every edge enters at its length d_C; rank at t = #births <= t; offset radius r = t/2")
    write_json(joinpath(out, "summary.json"), summary)
    println("timings: ", T)
end

main(ARGS)
