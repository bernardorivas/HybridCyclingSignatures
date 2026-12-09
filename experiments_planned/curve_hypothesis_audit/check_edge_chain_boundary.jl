#!/usr/bin/env julia
#
# Checks whether the chain assigned to an edge (p, q) is a path from the box of p to the box of q
# in the nerve of Y (boundary = [box(q)] - [box(p)]), for the package's literal edge map and for
# the corrected one (positions divided by boxsize before edge_boxes_sphere_bundle; see
# cha_common.jl). A chain with another boundary makes the sum over a closed edge cycle fail to be
# a cycle in Y. Counts by the Chebyshev box distance of the endpoints, for all consecutive pairs
# and all other pairs with d_C <= --edge-max.
#
# julia --project=<code>/period_doubling/julia check_edge_chain_boundary.jl --positions P --tangents T \
#   --boxsize 0.3 --sb-radius 1 [--stride 1] --edge-max 0.5 --out-dir DIR

include(joinpath(@__DIR__, "cha_common.jl"))

function main(args)
    o = parse_cli(args, Dict("positions" => "", "tangents" => "", "boxsize" => "", "sb-radius" => "1",
        "stride" => "1", "edge-max" => "", "out-dir" => "", "label" => ""))
    mkpath(o["out-dir"])
    boxsize = parse(Float64, o["boxsize"]); sbf = parse(Float64, o["sb-radius"]); sbr = isinteger(sbf) ? Int(sbf) : sbf
    X, TX = load_lift(o["positions"], o["tangents"], parse(Int, o["stride"]))
    d, N = size(X)
    ts = utb_trajectory_space_from_trajectory(X, TX, boxsize, sbr; flt_max_heuristic=boxsize)
    cs = get_comparison_space(ts); car = CS.carrier(cs); metric = get_metric(ts)
    M = get_trajectory(ts).trajectory
    edge_max = parse(Float64, o["edge-max"])
    # per box distance: n, literal ok, literal zero chain, corrected ok, corrected zero chain, corrected error
    counts = Dict{Int,Vector{Int}}()
    for j in 1:N, i in 1:j-1
        dij = metric(@view(M[:, i]), @view(M[:, j]))
        (j == i + 1 || dij <= edge_max) || continue
        p = M[:, i]; q = M[:, j]
        bd = maximum(abs.(sb_box(cs, p) .- sb_box(cs, q)))
        c = get!(counts, bd, zeros(Int, 6))
        c[1] += 1
        chl = edge_chain(cs, p, q, :literal)
        c[2] += chain_has_endpoint_boundary(cs, car, p, q, chl); c[3] += isempty(chl.nzind)
        try
            chc = edge_chain(cs, p, q, :corrected)
            c[4] += chain_has_endpoint_boundary(cs, car, p, q, chc); c[5] += isempty(chc.nzind)
        catch
            c[6] += 1
        end
    end
    open(joinpath(o["out-dir"], "edge_chain_boundary.csv"), "w") do io
        println(io, "endpoint_box_distance,n_edges,literal_boundary_equals_endpoints,literal_zero_chain,corrected_boundary_equals_endpoints,corrected_zero_chain,corrected_error")
        for bd in sort(collect(keys(counts)))
            c = counts[bd]
            println(io, "$bd," * join(c, ","))
            println("box distance $bd: $(c[1]) edges; literal: endpoint boundary $(c[2]), zero chain $(c[3]); corrected: endpoint boundary $(c[4]), zero chain $(c[5]), error $(c[6])")
        end
    end
end

main(ARGS)
