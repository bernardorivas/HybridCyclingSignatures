#!/usr/bin/env julia
#
# F_43 recomputation (2026-11-19), part 2: beta_1 of the E1 comparison space over F_2, F_3, F_43 as the package holds it, and a check that the package's integer cohomology basis h1 annotates H_1(Y; F_p) faithfully.
#
# Y is built exactly as run_cycling_signatures.jl builds it (positions in units of the box size, package box size 1, sb_cubical_vr_comparison_space_via_cover on the space points), and its boxes are compared with the stored boxes.csv. The package's betti_1 is the number of rows of an integer cohomology basis (H1Cohomology, integer row reductions), not a mod-p number. For each prime p:
#   beta_1(Y; F_p) = dim Z_1 - rank_p(d_2) on the package complex (flag complex of the boxes at Chebyshev distance one), with dim Z_1 = E - V + c;
#   the rank over F_p of (h1 mod p) on the fundamental cycles of a spanning forest, which is the rank of the annotation H_1(Y; F_p) -> F_p^beta used by the package and by E1_modes.jl.
# The annotation is faithful over F_p when the two agree. Also written: the gcd of the integer annotations of the fundamental cycles, and the integer annotation of one period of the dense reference cloud a0_ideal_N2048 closed by its closing edge (the class of A).
# The rank and forest code follows curve_hypothesis_audit/families/fu_prime_betti.jl, which builds Y from a lift instead.
#
# julia --project=<code>/period_doubling/julia f43_tube_betti.jl --space-dir D --space-base tube --stored-boxes <E1>/signatures/tube_main/boxes.csv \
#   --clouds-dir <E1>/clouds --boxsize 0.04 --sb-radius 1 [--fields 2,3,43] --out file.json

import Pkg
Pkg.activate(normpath(joinpath(@__DIR__, "..", "..", "period_doubling", "julia")); io=devnull)
using CyclingSignatures
using DelimitedFiles, LinearAlgebra, SparseArrays, Printf
const CS = CyclingSignatures

function parse_cli(args, d)
    o = copy(d)
    i = 1
    while i <= length(args)
        k = args[i][3:end]
        haskey(o, k) || error("unknown argument $(args[i])")
        o[k] = args[i+1]; i += 2
    end
    return o
end

function load_lift(dir, base, unit)
    X = Matrix(transpose(readdlm(joinpath(dir, base * "_positions.csv"), ' ', Float64))) ./ unit
    TX = Matrix(transpose(readdlm(joinpath(dir, base * "_tangents.csv"), ' ', Float64)))
    for i in 1:size(TX, 2)
        @views TX[:, i] ./= norm(TX[:, i])
    end
    return [X; TX]
end

function rank_mod_p(cols::Vector{Vector{Tuple{Int,Int}}}, p::Int)
    pivot_col = Dict{Int,Int}()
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
                inv = invmod(c[low], p)
                for k in keys(c)
                    c[k] = mod(c[k] * inv, p)
                end
                push!(reduced, c); pivot_col[low] = length(reduced); rk += 1
                break
            else
                b = reduced[j]; f = c[low]
                for (k, v) in b
                    nv = mod(get(c, k, 0) - f * v, p)
                    nv == 0 ? delete!(c, k) : (c[k] = nv)
                end
            end
        end
    end
    return rk
end

function dense_rank_mod_p(A::Matrix{Int}, p::Int)
    M = mod.(A, p); m, n = size(M); rk = 0
    for j in 1:n
        rk == m && break
        piv = 0
        for i in rk+1:m
            if M[i, j] != 0; piv = i; break; end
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

jstr(x::AbstractString) = "\"" * replace(x, "\\" => "\\\\", "\"" => "\\\"") * "\""
jstr(x::Bool) = string(x)
jstr(x::Integer) = string(x)
jstr(x::AbstractFloat) = isfinite(x) ? repr(x) : "null"
jstr(x::AbstractVector) = "[" * join(jstr.(x), ", ") * "]"
jstr(x::AbstractDict) = "{" * join(["$(jstr(string(k))): $(jstr(v))" for (k, v) in sort(collect(x); by=first)], ", ") * "}"

function main(args)
    o = parse_cli(args, Dict("space-dir" => "", "space-base" => "tube", "stored-boxes" => "", "clouds-dir" => "",
        "boxsize" => "0.04", "sb-radius" => "1", "fields" => "2,3,43", "out" => ""))
    isempty(o["out"]) && error("--out is required")
    isfile(o["out"]) && error("$(o["out"]) exists")
    boxsize = parse(Float64, o["boxsize"]); sb_radius = parse(Int, o["sb-radius"])
    unit = boxsize    # as run_cycling_signatures.jl with --rescale-positions true
    fields = parse.(Int, split(o["fields"], ","))
    M_space = load_lift(o["space-dir"], o["space-base"], unit)
    cs = sb_cubical_vr_comparison_space_via_cover(M_space, boxsize / unit, sb_radius)
    car = CS.carrier(cs)
    stored = Matrix(transpose(readdlm(o["stored-boxes"], ',', Int)))
    boxes_equal = stored == car.pts
    println("boxes equal to the stored run: $boxes_equal")
    boxes_equal || error("comparison space differs from the stored run")
    H = Matrix{Int}(car.h1); beta = size(H, 1)
    V = size(car.pts, 2); E1 = car.cplx.cells[1]; E2 = car.cplx.cells[2]; E = length(E1); T = length(E2)
    eidx = Dict{Vector{Int},Int}(s.vertices => k for (k, s) in enumerate(E1))
    adj = [Tuple{Int,Int,Int}[] for _ in 1:V]
    for (k, s) in enumerate(E1)
        a, b = s.vertices
        push!(adj[a], (b, k, 1)); push!(adj[b], (a, k, -1))
    end
    phi = zeros(Int, beta, V); comp = zeros(Int, V); ncomp = 0; in_tree = falses(E)
    for root in 1:V
        comp[root] != 0 && continue
        ncomp += 1; comp[root] = ncomp; queue = [root]
        while !isempty(queue)
            u = popfirst!(queue)
            for (v, k, sgn) in adj[u]
                if comp[v] == 0
                    comp[v] = ncomp; in_tree[k] = true
                    phi[:, v] = phi[:, u] .+ sgn .* H[:, k]
                    push!(queue, v)
                end
            end
        end
    end
    dimZ1 = E - (V - ncomp)
    nontree = findall(!, in_tree)
    Ann = zeros(Int, beta, length(nontree))
    for (c, k) in enumerate(nontree)
        a, b = E1[k].vertices
        Ann[:, c] = H[:, k] .+ phi[:, a] .- phi[:, b]
    end
    cols = Vector{Vector{Tuple{Int,Int}}}(undef, T)
    cocycle_ok = true
    for (t, s) in enumerate(E2)
        a, b, c = s.vertices
        e1 = eidx[[b, c]]; e2 = eidx[[a, c]]; e3 = eidx[[a, b]]
        cols[t] = sort([(e1, 1), (e2, -1), (e3, 1)])
        for r in 1:beta
            H[r, e1] - H[r, e2] + H[r, e3] == 0 || (cocycle_ok = false)
        end
    end
    g = beta == 0 ? 0 : reduce(gcd, vec(Ann); init=0)
    println("V=$V E=$E T=$T components=$ncomp dim Z_1=$dimZ1 package beta (rows of h1)=$beta cocycle over Z: $cocycle_ok gcd of fundamental-cycle annotations: $g")

    # class of A: one period of the dense reference cloud (samples 1..2048 of a0_ideal_N2048) closed by the edge (2048, 1)
    M = load_lift(o["clouds-dir"], "a0_ideal_N2048", unit)
    n = 2048
    ann_A = zeros(Int, beta)
    for k in 1:n
        p = M[:, k]; q = M[:, k == n ? 1 : k + 1]
        ann_A .+= Int.(CS.annotate_chain(car, CS.map_edge_to_cubes(cs, p, q)))
    end
    println("integer annotation of the closed period of a0_ideal_N2048: $ann_A")

    res = Dict{String,Any}()
    for p in fields
        rk2 = rank_mod_p(cols, p)
        betap = dimZ1 - rk2
        annrk = beta == 0 ? 0 : dense_rank_mod_p(Ann, p)
        res["F_$p"] = Dict{String,Any}("rank_d2" => rk2, "beta_1_Y" => betap, "annotation_rank_on_H1" => annrk,
            "annotation_faithful" => annrk == betap, "class_of_A_nonzero" => any(x -> mod(x, p) != 0, ann_A))
        println("F_$p: rank d_2 = $rk2, beta_1(Y; F_$p) = $betap, annotation rank = $annrk, faithful: $(annrk == betap), [A] nonzero: $(res["F_$p"]["class_of_A_nonzero"])")
    end
    out = Dict{String,Any}("space" => joinpath(o["space-dir"], o["space-base"]), "boxsize" => boxsize, "sb_radius" => sb_radius,
        "position_unit" => unit, "boxes_equal_stored" => boxes_equal, "n_boxes" => V, "n_edges" => E, "n_triangles" => T,
        "n_components" => ncomp, "dim_Z1" => dimZ1, "beta_package_rows_of_h1" => beta, "cocycle_h1_d2_zero_over_Z" => cocycle_ok,
        "max_abs_h1_entry" => isempty(H) ? 0 : maximum(abs, H), "gcd_fundamental_cycle_annotations" => g,
        "integer_annotation_of_A_period" => ann_A, "fields" => res)
    open(o["out"], "w") do io
        println(io, jstr(out))
    end
end

main(ARGS)
