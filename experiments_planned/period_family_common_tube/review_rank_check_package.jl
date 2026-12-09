# Review check of E4: ranks and integer classes from CyclingSignatures.jl, written without the experiment's driver.
import Pkg
Pkg.activate("/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/period_doubling/julia"; io=devnull)
using CyclingSignatures, DelimitedFiles, LinearAlgebra, Printf

const L = "/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs/period_family_common_tube_2026-11-17/lifts_spacing0p005"

function lift(base)
    P = readdlm(joinpath(L, base * "_positions.csv"), ' ', Float64)
    U = readdlm(joinpath(L, base * "_tangents.csv"), ' ', Float64)
    U = U ./ sqrt.(sum(U .^ 2, dims=2))
    return Matrix(transpose(hcat(P, U)))
end

function closed_loop_class(Y, M)
    n = size(M, 2)
    edges = [(i, i + 1) for i in 1:n-1]
    push!(edges, (1, n))
    coeffs = [ones(Int, n - 1); -1]
    return collect(map_cycle(Y, M, edges, coeffs))
end

out = open(ARGS[1], "w")
for (slope, m) in (("4p75", 2), ("5p00", 4))
    A = lift("compass_slope$(slope)_period$(m)_orbit_corner_filled")
    G = lift("compass_slope$(slope)_period1_orbit_corner_filled")
    metric = DynamicDistance(5, 1.0)
    b = 0.45
    Y = sb_cubical_vr_comparison_space_via_cover(hcat(G, A), b, 1)
    Y1 = sb_cubical_vr_comparison_space_via_cover(G, b, 1)
    println(out, "period$m b=$b beta1(Y_U)=$(betti_1(Y)) beta1(Y_1)=$(betti_1(Y1))")
    println(out, "period$m integer class of closed daughter loop: $(closed_loop_class(Y, A)); of period-1 loop: $(closed_loop_class(Y, G))")
    n = size(A, 2)
    space = TrajectorySpace(RefinedEquidistantTrajectory(A, collect(1:n+1)), Y, metric, 0.1)
    for p in (2, 43, 3)
        sig = cycling_signature(space, 1:n, 0.1; field=FF{p})
        ranks = [(t, dimension(sig, t)) for t in (0.004, 0.006, 0.01, 0.04, 0.066, 0.0666, 0.0667, 0.0689, 0.0691, 0.08, 0.1)]
        println(out, "period$m F$p births=$(sig.birth_vector) vectors=$(sig.cycling_matrix) ranks=$(ranks)")
    end
    flush(out)
end
close(out)
