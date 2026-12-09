# Short form of defect2_fix_edge.jl (CyclingSignatures.jl feda773, comparison-space.jl lines 99-195). Run: JULIA_NUM_THREADS=1 julia --project=<path to CyclingSignatures.jl at commit feda773> defect2_short.jl
using CyclingSignatures
const CS = CyclingSignatures
ring = reduce(hcat, [[x, y] for x in -2:2 for y in -2:2 if max(abs(x), abs(y)) == 2])
car = CS.CubicalVRCarrier(ring)                                 # 16 boxes around a hole, beta_1 = 1
@show [car.pts[:, i] for i in CS.fix_edge(car, [-2, 0], [2, 0])]
edge = induced_one_chain(car, [[-2, 0], [2, 0]])               # straight edge across the hole
upper = [[2, 0], [2, 1], [2, 2], [1, 2], [0, 2], [-1, 2], [-2, 2], [-2, 1], [-2, 0]]
lower = [[b[1], -b[2]] for b in upper]                          # mirror image in y
@show annotate_chain(car, induced_one_chain(car, upper) + edge)
@show annotate_chain(car, induced_one_chain(car, lower) + edge)
# U-shaped carrier: the ends (0,0) and (0,2) are joined only through x = 6, outside the window dist + 2
carU = CS.CubicalVRCarrier(reduce(hcat, vcat([[x, 0] for x in 0:6], [[6, 1]], [[x, 2] for x in 0:6])))
induced_one_chain(carU, [[0, 0], [0, 1], [0, 2]])
