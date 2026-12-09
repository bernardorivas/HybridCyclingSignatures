#!/usr/bin/env julia
#
# Checks behind the note package-defects-for-David-Hien.md, on stored data (read only).
#
# A. Integrate-and-fire benchmark (E1), raw arm with differences within arcs, one-period segment b1.00 that
#    contains a reset, N = 64, 128, 256, 512: the boxes of the reset edge (the longest consecutive step of the
#    segment), how many are in the tube carrier, whether fix_edge is called, and where its route runs
#    (position label y < 0 is the cylinder half of the tube, which raw samples never visit). Positions in box
#    units, box size 1, as the E1 driver passes them, so the scaling of comparison-space.jl:434 plays no role.
# B. Archived raw compass period-2 lift (stride 2, box size 0.3, sb_radius 1): the first three jump edges,
#    mapped by induced_one_chain with the package's box list and with the positions divided by the box size
#    before edge_boxes_sphere_bundle; the error text of the second.
#
# Run: JULIA_NUM_THREADS=1 julia --project=<code>/period_doubling/julia defect2_effects_check.jl <code dir>

using CyclingSignatures
using DelimitedFiles
using LinearAlgebra
const CS = CyclingSignatures

code = ARGS[1]
E1 = joinpath(code, "experiments_planned/outputs/integrate_fire_benchmark_2026-11-17")
const B = 0.04

loadM(dir, base) = [Matrix(transpose(readdlm(joinpath(dir, base * "_positions.csv"), ' ', Float64)));
                    Matrix(transpose(readdlm(joinpath(dir, base * "_tangents.csv"), ' ', Float64)))]
inunits(M) = [M[1:2, :] ./ B; M[3:4, :]]
cheb(a, b) = maximum(abs.(a .- b))

println("A. E1 raw arm, differences within arcs, segment b1.00")
tube = inunits(loadM(joinpath(E1, "comparison_space"), "tube"))
space = sb_cubical_vr_comparison_space_via_cover(tube, 1.0, 1)
car = space.carrier
println("tube carrier in box units: $(size(car.pts, 2)) boxes, beta_1 = $(betti_1(space))")
seg = readdlm(joinpath(E1, "segments.csv"), ',', String; skipstart=1)
stored = Dict{Tuple{String,String},String}()
for line in readlines(joinpath(E1, "signatures/tube_raw/signatures.csv"))[2:end]
    f = split(line, ','); stored[(String(f[1]), String(f[2]))] = "n_bars=$(f[6]) first_birth=$(f[8])"
end
for N in (64, 128, 256, 512)
    case = "a1_raw_within_N" * lpad(N, 4, '0')
    k = findfirst(r -> seg[r, 1] == case && seg[r, 2] == "b1.00", 1:size(seg, 1))
    start, len = parse(Int, seg[k, 3]), parse(Int, seg[k, 4])
    M = inunits(loadM(joinpath(E1, "clouds"), case))
    steps = [norm(M[1:2, i+1] - M[1:2, i]) for i in start:start+len-2]
    i = start + argmax(steps) - 1
    eb = CS.edge_boxes(space, M[:, i], M[:, i+1])
    kept = [b for b in eb if !isempty(searchsorted(eachcol(car.pts), b))]
    route = Vector{Vector{Int}}(); nfix = 0
    for j in 1:length(kept)-1
        if cheb(kept[j], kept[j+1]) <= 1
            push!(route, kept[j])
        else
            nfix += 1
            append!(route, [car.pts[:, m] for m in CS.fix_edge(car, kept[j], kept[j+1])[1:end-1]])
        end
    end
    isempty(kept) || push!(route, kept[end])
    ys = [b[2] for b in route]
    ysamp = round.(Int, M[2, start:start+len-1])
    println("$case: reset edge ($i, $(i+1)), $(length(eb)) boxes, $(length(kept)) in the carrier, fix_edge calls $nfix, route $(length(route)) boxes with y in [$(minimum(ys)), $(maximum(ys))], $(count(<(0), ys)) with y < 0; samples of the segment have y label in [$(minimum(ysamp)), $(maximum(ysamp))]; stored: $(stored[(case, "b1.00")])")
end

println("\nB. Archived raw compass period 2, stride 2, box size 0.3")
pd = joinpath(code, "period_doubling/data/compass_gait")
X = Matrix(transpose(readdlm(joinpath(pd, "compass_period2_positions.csv"), ' ', Float64)))[:, 1:2:end]
TX = Matrix(transpose(readdlm(joinpath(pd, "compass_period2_tangents.csv"), ' ', Float64)))[:, 1:2:end]
for j in 1:size(TX, 2); TX[:, j] ./= norm(TX[:, j]); end
cs = sb_cubical_vr_comparison_space_via_cover([X; TX], 0.3, 1)
carc = cs.carrier
println("carrier: $(size(carc.pts, 2)) boxes, beta_1 = $(betti_1(cs))")
d = size(X, 1)
for k in (18, 38, 56)                       # first three jump edges (k, k+1) of the audit's edge file
    x1 = [X[:, k]; TX[:, k]]; x2 = [X[:, k+1]; TX[:, k+1]]
    ebl = CS.edge_boxes(cs, x1, x2)
    chl = induced_one_chain(carc, copy(ebl))
    ebc = CS.edge_boxes_sphere_bundle(x1[1:d] ./ 0.3, x2[1:d] ./ 0.3, normalize(x1[d+1:end], Inf), normalize(x2[d+1:end], Inf), 1)
    inY = count(b -> !isempty(searchsorted(eachcol(carc.pts), b)), ebc)
    res = try
        ch = induced_one_chain(carc, copy(ebc)); "chain with $(count(!iszero, ch)) nonzero entries"
    catch e
        "error: " * sprint(showerror, e)
    end
    println("jump edge $k: position step $(round(norm(X[:, k+1] - X[:, k]), digits=4)); package box list: $(length(ebl)) boxes, chain with $(count(!iszero, chl)) nonzero entries; positions in box units: $(length(ebc)) boxes, $inY in the carrier, induced_one_chain: $res")
end
