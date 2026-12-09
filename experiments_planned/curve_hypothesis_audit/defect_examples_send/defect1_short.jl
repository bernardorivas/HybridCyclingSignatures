# Short form of defect1_edge_boxes_units.jl (CyclingSignatures.jl feda773, comparison-space.jl line 434). Run: JULIA_NUM_THREADS=1 julia --project=<path to CyclingSignatures.jl at commit feda773> defect1_short.jl
using CyclingSignatures, LinearAlgebra
const CS = CyclingSignatures
pt(t) = [cos(t), sin(t), -sin(t), cos(t)]                      # unit circle with unit tangent
dense = reduce(hcat, [pt(2pi * k / 600) for k in 0:599])
cs = sb_cubical_vr_comparison_space_via_cover(dense, 0.3, 1)    # box size 0.3, sb_radius 1
x1, x2 = pt(0.0), pt(0.6)                                       # endpoint boxes [3,0,0,1] and [3,2,-1,1]
@show CS.edge_boxes(cs, x1, x2)
@show CS.map_edge_to_cubes(cs, x1, x2)
@show CS.edge_boxes_sphere_bundle(x1[1:2] ./ 0.3, x2[1:2] ./ 0.3, normalize(x1[3:4], Inf), normalize(x2[3:4], Inf), 1)
# one turn with a gap of angle 0.6: dense samples, only the closing edge is long
M = reduce(hcat, [pt(t) for t in range(0.6, 2pi, length=400)])
ts = TrajectorySpace(RefinedEquidistantTrajectory(M), cs, DynamicDistance(2, 0.3), 0.7)
@show cycling_signature(ts, 1:400, 0.7).birth_vector
# the same data with positions in box units (box size 1, metric weight and threshold divided by 0.3)
s = [1 / 0.3, 1 / 0.3, 1, 1]
cs1 = sb_cubical_vr_comparison_space_via_cover(s .* dense, 1.0, 1)
ts1 = TrajectorySpace(RefinedEquidistantTrajectory(s .* M), cs1, DynamicDistance(2, 1.0), 0.7 / 0.3)
@show 0.3 .* cycling_signature(ts1, 1:400, 0.7 / 0.3).birth_vector
