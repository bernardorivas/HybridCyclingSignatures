#!/usr/bin/env julia
#
# Minimal example for fix_edge (CyclingSignatures.jl feda773, src/comparison-space.jl lines 135-152) and the
# breadth-first search it calls (lines 154-195). induced_one_chain (lines 99-133) drops the boxes of an edge
# that are not in the carrier and joins two remaining boxes that are not adjacent by fix_edge: a shortest box
# path among the carrier boxes within Chebyshev distance dist + 2 of both ends.
#
# Carrier: the 16 boxes of Chebyshev norm 2 in Z^2 (a square ring around a hole), beta_1 = 1. Part 1: the
# straight edge from box (-2,0) to box (2,0) crosses the hole. Part 2: a U-shaped carrier whose two ends are
# joined only outside the search window of fix_edge.
#
# Run: JULIA_NUM_THREADS=1 julia --project=<path to CyclingSignatures.jl at commit feda773> defect2_fix_edge.jl

using CyclingSignatures
const CS = CyclingSignatures

function path_chain(car, boxes)
    # chain of a path of successively adjacent carrier boxes
    v = zeros(Int, length(car.cplx.cells[1]))
    idx = [only(searchsorted(eachcol(car.pts), b)) for b in boxes]
    for k in 1:length(idx)-1
        e = CS.Simplex([idx[k], idx[k+1]])
        v[searchsortedfirst(car.cplx.cells[1], e)] += sign(idx[k+1] - idx[k])
    end
    return v
end

ring = [[x, y] for x in -2:2 for y in -2:2 if max(abs(x), abs(y)) == 2]
car = CS.CubicalVRCarrier(reduce(hcat, ring))
println("ring carrier: $(size(car.pts, 2)) boxes, beta_1 = $(size(car.h1, 1))")

println("\n1. Edge across the hole")
p, q = [-2, 0], [2, 0]
straight = CS.edge_boxes([-2.0, 0.0], [2.0, 0.0])          # boxes met by the straight segment
println("boxes of the straight segment: $straight")
fwd = CS.fix_edge(car, p, q)
bwd = CS.fix_edge(car, q, p)
println("fix_edge(p, q): $([car.pts[:, i] for i in fwd])")
println("fix_edge(q, p): $([car.pts[:, i] for i in bwd])")
cpq = induced_one_chain(car, [p, q])
cqp = induced_one_chain(car, [q, p])
println("annotation of the edge p -> q: $(annotate_chain(car, cpq)), of q -> p: $(annotate_chain(car, cqp)), of the closed path p -> q -> p: $(annotate_chain(car, cpq + cqp))")
upper = [[2, 0], [2, 1], [2, 2], [1, 2], [0, 2], [-1, 2], [-2, 2], [-2, 1], [-2, 0]]   # from q to p through y > 0
lower = [[2, 0], [2, -1], [2, -2], [1, -2], [0, -2], [-1, -2], [-2, -2], [-2, -1], [-2, 0]]
println("upper half q -> p, closed by the edge p -> q: annotation $(annotate_chain(car, path_chain(car, upper) + cpq))")
println("lower half q -> p (its mirror image in y), closed by the same edge: annotation $(annotate_chain(car, path_chain(car, lower) + cpq))")

println("\n2. U-shaped carrier: ends (0,0) and (0,2), joined only through x = 6")
U = vcat([[x, 0] for x in 0:6], [[6, 1]], [[x, 2] for x in 0:6])
carU = CS.CubicalVRCarrier(reduce(hcat, U))
println("carrier: $(size(carU.pts, 2)) boxes, beta_1 = $(size(carU.h1, 1)); the box (0,1) of the straight segment is not in it")
try
    ch = induced_one_chain(carU, [[0, 0], [0, 1], [0, 2]])
    println("induced_one_chain: $(ch)")
catch e
    println("induced_one_chain: error: $(sprint(showerror, e))")
end
