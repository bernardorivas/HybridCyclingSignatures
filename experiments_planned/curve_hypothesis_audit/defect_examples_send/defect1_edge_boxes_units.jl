#!/usr/bin/env julia
#
# Minimal example for edge_boxes(::SBCubicalComparisonSpace, x1, x2) at CyclingSignatures.jl feda773,
# src/comparison-space.jl lines 412-435. The endpoint boxes are computed in box units (x / boxsize),
# but when they are two or more apart, line 434 passes the positions x1[1:d], x2[1:d] to
# edge_boxes_sphere_bundle without dividing by the box size.
#
# Part 1: one edge of a unit circle with unit tangents, box size 0.3. Part 2: a coarse trajectory on
# the same circle in the comparison space of a dense sampling, through cycling_signature.
#
# Run: JULIA_NUM_THREADS=1 julia --project=<path to CyclingSignatures.jl at commit feda773> defect1_edge_boxes_units.jl

using CyclingSignatures
using LinearAlgebra
const CS = CyclingSignatures

const BOXSIZE = 0.3
const SBR = 1
const C = BOXSIZE * SBR           # the metric weight used by utb_trajectory_space_from_trajectory
const DC = DynamicDistance(2, C)

pt(t) = [cos(t), sin(t), -sin(t), cos(t)]          # position on the unit circle and unit tangent
box(x, b) = [round.(Int, x[1:2] ./ b); round.(Int, SBR .* normalize(x[3:4], Inf))]
cheb(a, b) = maximum(abs.(a .- b))

function boundary(car, ch)
    E = car.cplx.cells[1]
    bnd = Dict{Vector{Int},Int}()
    for (e, c) in zip(ch.nzind, ch.nzval)
        v = E[e].vertices
        bnd[car.pts[:, v[2]]] = get(bnd, car.pts[:, v[2]], 0) + c
        bnd[car.pts[:, v[1]]] = get(bnd, car.pts[:, v[1]], 0) - c
    end
    return filter(kv -> kv[2] != 0, bnd)
end

dense = reduce(hcat, [pt(2pi * k / 600) for k in 0:599])
cs = sb_cubical_vr_comparison_space_via_cover(dense, BOXSIZE, SBR)
car = CS.carrier(cs)
inY(b) = !isempty(searchsorted(eachcol(car.pts), b))
println("comparison space: $(size(car.pts, 2)) boxes, beta_1 = $(betti_1(cs))")

println("\n1. One edge, from angle 0 to angle 0.6")
x1, x2 = pt(0.0), pt(0.6)
b1, b2 = box(x1, BOXSIZE), box(x2, BOXSIZE)
println("endpoint boxes (positions / boxsize, direction label): $b1 and $b2, Chebyshev distance $(cheb(b1, b2)), both in Y: $(inY(b1) && inY(b2))")
eb = CS.edge_boxes(cs, x1, x2)
println("package edge_boxes:  $eb")
println("  boxes in Y: $(count(inY, eb)) of $(length(eb))")
ch = CS.map_edge_to_cubes(cs, x1, x2)
println("  map_edge_to_cubes: $(count(!iszero, ch)) nonzero entries, boundary $(boundary(car, ch))")
ebc = CS.edge_boxes_sphere_bundle(x1[1:2] ./ BOXSIZE, x2[1:2] ./ BOXSIZE, normalize(x1[3:4], Inf), normalize(x2[3:4], Inf), SBR)
println("positions divided by boxsize before the same call: $ebc")
println("  boxes in Y: $(count(inY, ebc)) of $(length(ebc))")
chc = induced_one_chain(car, copy(ebc))
println("  induced_one_chain: $(count(!iszero, chc)) nonzero entries, boundary $(boundary(car, chc)) (expected +1 at $b2, -1 at $b1)")
# The plain cubical space divides by the box size in every branch (lines 399-410):
cpos = cubical_vr_comparison_space_via_cover(dense[1:2, :], BOXSIZE)
println("CubicalComparisonSpace (positions only), same edge: $(CS.edge_boxes(cpos, x1[1:2], x2[1:2]))")

println("\n2. Coarse trajectory, 12 samples per turn, two turns, in the comparison space of the dense sampling")
M = reduce(hcat, [pt(2pi * k / 12) for k in 0:23])
steps = [DC(M[:, k], M[:, k+1]) for k in 1:23]
dists = [cheb(box(M[:, k], BOXSIZE), box(M[:, k+1], BOXSIZE)) for k in 1:23]
println("consecutive d_C $(round(minimum(steps), digits=4)) to $(round(maximum(steps), digits=4)); consecutive edges with endpoint boxes >= 2 apart: $(count(>=(2), dists)) of 23")
r_max = 0.3
ts = TrajectorySpace(RefinedEquidistantTrajectory(M), cs, DynamicDistance(2, C), r_max)
sig = cycling_signature(ts, 1:24, r_max)
println("package, positions in the original unit: births $(collect(sig.birth_vector)), rank at t = 0.3: $(dimension(sig, 0.3))")
# Workaround used in our drivers: positions in box units, box size 1, metric and threshold divided by the box size.
cs1 = sb_cubical_vr_comparison_space_via_cover([dense[1:2, :] ./ BOXSIZE; dense[3:4, :]], 1.0, SBR)
M1 = [M[1:2, :] ./ BOXSIZE; M[3:4, :]]
ts1 = TrajectorySpace(RefinedEquidistantTrajectory(M1), cs1, DynamicDistance(2, C / BOXSIZE), r_max / BOXSIZE)
sig1 = cycling_signature(ts1, 1:24, r_max / BOXSIZE)
println("package, positions in box units:     births $(BOXSIZE .* collect(sig1.birth_vector)) (original unit), rank at t = 0.3: $(dimension(sig1, 0.3 / BOXSIZE))")
println("same boxes in both spaces: $(car.pts == CS.carrier(cs1).pts)")

println("\n3. Dense trajectory, one turn with a gap of angle 0.6 (only the closing edge is long), threshold 0.7")
M = reduce(hcat, [pt(t) for t in range(0.6, 2pi, length=400)])
steps = [DC(M[:, k], M[:, k+1]) for k in 1:399]
println("largest consecutive d_C $(round(maximum(steps), digits=5)) (max_consecutive_distance), closing pair d_C $(round(DC(M[:, 1], M[:, end]), digits=5)), its endpoint boxes $(cheb(box(M[:, 1], BOXSIZE), box(M[:, end], BOXSIZE))) apart")
r_max = 0.7
ts = TrajectorySpace(RefinedEquidistantTrajectory(M), cs, DynamicDistance(2, C), r_max)
sig = cycling_signature(ts, 1:400, r_max)
println("package, positions in the original unit: births $(collect(sig.birth_vector)), rank at t = 0.7: $(dimension(sig, 0.7))")
M1 = [M[1:2, :] ./ BOXSIZE; M[3:4, :]]
ts1 = TrajectorySpace(RefinedEquidistantTrajectory(M1), cs1, DynamicDistance(2, C / BOXSIZE), r_max / BOXSIZE)
sig1 = cycling_signature(ts1, 1:400, r_max / BOXSIZE)
println("package, positions in box units:     births $(BOXSIZE .* collect(sig1.birth_vector)) (original unit), rank at t = 0.7: $(dimension(sig1, 0.7 / BOXSIZE))")
