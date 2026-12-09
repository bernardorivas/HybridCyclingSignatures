#!/usr/bin/env julia
#
# Curve hypothesis audit of E1 (integrate-and-fire benchmark): consecutive distances, the package's curve_hypothesis_violations, and ranks in modes curve, split and cloud in the fixed comparison space of the benchmark.
#
# T3 (signature_modes.jl) builds Y from the sample points of the lift. E1 evaluates every cloud in one fixed Y built from a separate point set (tube or ideal), with positions passed in units of the box size. This driver therefore rebuilds the trajectory space exactly as experiments_planned/integrate_fire_benchmark/run_cycling_signatures.jl does (same loading, same rescaling, same sb_cubical_vr_comparison_space_via_cover call, same DynamicDistance(2, C / unit), same TrajectorySpace) and computes the ranks with the algorithm of T3: every edge (p_i, p_j) is sent to Y by the package's map_edge_to_cubes and annotated by annotate_chain (mod p); for a segment and a filtration of its edges, union-find with vector-valued potentials adds the edges in order of filtration value, and the births are the filtration values of the edges that close a cycle with an annotation independent of the earlier ones. An edge enters at its length d_C, and the rank at r is the number of births <= r, as in the package and in the stored rank_grid.csv.
#
# Modes (filtration value of a consecutive edge (k, k+1); every other pair enters at its length):
#   curve     0 for every consecutive edge (the package's cycles; validated against the stored births and against the package itself)
#   split     0 for flow and cylinder edges of the ground-truth classes; seam, jump and other consecutive edges at their length
#   splitdet  0 for edges that the T2 fixed threshold rule did not flag; flagged edges at their length (only where that rule reported status ok)
#   cloud     its length (graph of the Vietoris-Rips filtration, no curve hypothesis)
#
# Edge maps: literal (the package's map_edge_to_cubes) and, with --edge-maps literal,corrected, the corrected map of cha_common.jl (positions divided by boxsize in the branch of box distance >= 2). With --rescale-positions true the package box size is 1 and the two maps coincide, so only literal is computed.
#
# Radii are in the original unit everywhere in the outputs (births = unit * package births, as the driver writes them); the package calls receive radius / unit.
#
# julia --project=<code>/period_doubling/julia E1_modes.jl --clouds-dir D --segments S --space-dir D --space-base tube \
#   --boxsize 0.04 --sb-radius 1 --C 0.3183098861837907 --r-max 0.3 --field 2 --case-regex '^a2' --rescale-positions true \
#   --edges-dir <prep>/edges --detect-dir <prep>/detection --radii <prep>/radii/<run>_radii.csv --stored-dir <E1>/signatures/<run> \
#   [--edge-maps literal] [--package-check-segments a1.00,b1.25] --out-dir DIR

include(joinpath(@__DIR__, "..", "cha_common.jl"))
using Random
using SparseArrays

# ---------------------------------------------------------------------------
# mod-p basis and union-find with potentials (same algorithm as signature_modes.jl)
# ---------------------------------------------------------------------------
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
    fill!(pv, 0)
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
    if v != root
        @inbounds for t in axes(U.off, 1); pv[t] = U.off[t, v]; end
    end
    return root
end

"""Births (package units) of one segment a:b for the filtration F over the sorted edge order perm."""
function segment_births(U, perm, F, EI, EJ, A, mapped, a, b, beta, prime, fstop)
    reset!(U, a, b)
    B = Basis(); bl = Float64[]
    pv1 = zeros(Int, beta); pv2 = zeros(Int, beta); stack = Int[]; c = zeros(Int, beta)
    for e in perm
        f = F[e]
        f > fstop && break
        i = Int(EI[e]); j = Int(EJ[e])
        (i >= a && j <= b) || continue
        mapped[e] || continue
        r1 = find!(U, i, pv1, prime, stack)
        r2 = find!(U, j, pv2, prime, stack)
        if r1 != r2
            if U.size[r1] >= U.size[r2]
                for t in 1:beta; U.off[t, r2] = mod(pv1[t] + A[t, e] - pv2[t], prime); end
                U.parent[r2] = r1; U.size[r1] += U.size[r2]
            else
                for t in 1:beta; U.off[t, r1] = mod(pv2[t] - A[t, e] - pv1[t], prime); end
                U.parent[r1] = r2; U.size[r2] += U.size[r1]
            end
        else
            for t in 1:beta; c[t] = mod(pv1[t] + A[t, e] - pv2[t], prime); end
            add_if_independent!(B, c, prime) && push!(bl, f)
            length(B.vecs) == beta && break
        end
    end
    return bl
end

# ---------------------------------------------------------------------------
# loading, as run_cycling_signatures.jl
# ---------------------------------------------------------------------------
function load_lift_e1(dir, base, position_unit)
    X = Matrix(transpose(readdlm(joinpath(dir, base * "_positions.csv"), ' ', Float64))) ./ position_unit
    TX = Matrix(transpose(readdlm(joinpath(dir, base * "_tangents.csv"), ' ', Float64)))
    size(X) == size(TX) || error("positions/tangents shape mismatch for $base")
    for i in 1:size(TX, 2)
        @views TX[:, i] ./= norm(TX[:, i])
    end
    return [X; TX]
end

function read_stored_signatures(path)
    d = Dict{Tuple{String,String},Vector{Float64}}()
    lines = readlines(path)
    hdr = split(lines[1], ",")
    ib = findfirst(==("births"), hdr); ie = findfirst(==("error"), hdr)
    for ln in lines[2:end]
        isempty(strip(ln)) && continue
        f = split(ln, ",")
        isempty(strip(f[ie])) || error("stored error for $(f[1]) $(f[2])")
        b = strip(f[ib])
        d[(String(f[1]), String(f[2]))] = isempty(b) ? Float64[] : parse.(Float64, split(b, ";"))
    end
    return d
end

function read_stored_grid(path)
    d = Dict{Tuple{String,String},Vector{Int}}()
    lines = readlines(path)
    radii = parse.(Float64, split(lines[1], ",")[3:end])
    for ln in lines[2:end]
        isempty(strip(ln)) && continue
        f = split(ln, ",")
        d[(String(f[1]), String(f[2]))] = parse.(Int, f[3:end])
    end
    return radii, d
end

function read_radii(path)
    d = Dict{Tuple{String,String},Vector{Tuple{String,Float64}}}()
    for ln in readlines(path)[2:end]
        isempty(strip(ln)) && continue
        f = split(ln, ",")
        push!(get!(d, (String(f[1]), String(f[2])), Tuple{String,Float64}[]), (String(f[3]), parse(Float64, f[4])))
    end
    return d
end

"""Repair statistics of one edge under a box list: boxes dropped (not in Y), gaps joined by fix_edge, box distance of the endpoints."""
function edge_repair(cs, car, p, q, map::Symbol)
    b1 = sb_box(cs, p); b2 = sb_box(cs, q)
    boxdist = maximum(abs.(b1 .- b2))
    eb = map === :literal ? CS.edge_boxes(cs, p, q) : edge_boxes_corrected(cs, p, q)
    cols = eachcol(car.pts)
    kept_idx = Int[]; kept = Vector{Vector{Int}}()
    ndrop = 0
    for box in eb
        ind = searchsorted(cols, box)
        if isempty(ind)
            ndrop += 1
        else
            push!(kept, box); push!(kept_idx, ind[1])
        end
    end
    keep = [i == 1 || kept_idx[i] != kept_idx[i-1] for i in eachindex(kept_idx)]
    kept = kept[keep]
    nfix = count(i -> CS.chebyshev(kept[i], kept[i+1]) != 1, 1:max(length(kept) - 1, 0))
    return (boxdist=boxdist, n_boxes=length(eb), n_dropped=ndrop, n_fix=nfix)
end

fmtv(v) = join(v, ";")
fmtb(x) = x === nothing ? "" : string(x)

function main(args)
    o = parse_cli(args, Dict(
        "clouds-dir" => "", "segments" => "", "space-dir" => "", "space-base" => "tube",
        "boxsize" => "0.04", "sb-radius" => "1", "C" => "0.3183098861837907", "r-max" => "0.3",
        "field" => "2", "n-radii" => "301", "case-regex" => ".", "rescale-positions" => "true",
        "edges-dir" => "", "detect-dir" => "", "radii" => "", "stored-dir" => "", "edge-maps" => "literal",
        "package-check-segments" => "a1.00,b1.25", "ext-step" => "0.001", "out-dir" => "", "label" => ""))
    out = o["out-dir"]; isempty(out) && error("--out-dir is required")
    for k in ("clouds-dir", "segments", "space-dir", "edges-dir", "radii", "stored-dir", "out-dir")
        isabspath(o[k]) || error("--$k must be an absolute path")
    end
    if isdir(out) && !isempty(readdir(out))
        error("output directory $out exists and is not empty")
    end
    mkpath(out); mkpath(joinpath(out, "consecutive"))
    t_start = time()
    boxsize = parse(Float64, o["boxsize"])
    sb_radius = parse(Int, o["sb-radius"])
    C = parse(Float64, o["C"])
    r_max = parse(Float64, o["r-max"])
    prime = parse(Int, o["field"])
    n_radii = parse(Int, o["n-radii"])
    case_regex = Regex(o["case-regex"])
    rescale = parse_bool(o["rescale-positions"])
    unit = rescale ? boxsize : 1.0
    pkg_boxsize = boxsize / unit
    pkg_r_max = r_max / unit
    ext_step = parse(Float64, o["ext-step"])
    maps = Symbol.(split(o["edge-maps"], ","))
    all(in((:literal, :corrected)), maps) || error("--edge-maps: literal and/or corrected")
    rescale && :corrected in maps && @warn "with rescaled positions the package box size is 1 and the corrected map equals the literal map"
    pkcheck = Set(String.(split(o["package-check-segments"], ",")))

    # comparison space, as the driver
    t0 = time()
    M_space = load_lift_e1(o["space-dir"], o["space-base"], unit)
    cs = sb_cubical_vr_comparison_space_via_cover(M_space, pkg_boxsize, sb_radius)
    car = CS.carrier(cs)
    beta = betti_1(cs)
    boxes = car.pts
    stored_boxes = Matrix(transpose(readdlm(joinpath(o["stored-dir"], "boxes.csv"), ',', Int)))
    boxes_equal = size(stored_boxes) == size(boxes) && stored_boxes == boxes
    println("comparison space: $(size(boxes, 2)) boxes, beta_1(Y) = $beta, boxes equal to the stored run: $boxes_equal ($(round(time() - t0, digits=1)) s)")
    boxes_equal || error("comparison space differs from the stored run")
    metric = DynamicDistance(2, C / unit)
    grid = collect(range(0.0, r_max; length=n_radii))

    stored = read_stored_signatures(joinpath(o["stored-dir"], "signatures.csv"))
    grid_stored_radii, stored_grid = read_stored_grid(joinpath(o["stored-dir"], "rank_grid.csv"))
    maximum(abs.(grid_stored_radii .- grid)) < 1e-9 || error("stored grid differs")
    radii_rep = read_radii(o["radii"])

    rows = readdlm(o["segments"], ',', String; skipstart=1)
    case_segments = Dict{String,Vector{Tuple{String,Int,Int}}}()
    case_order = String[]
    for k in 1:size(rows, 1)
        case = String(rows[k, 1])
        occursin(case_regex, case) || continue
        haskey(case_segments, case) || push!(case_order, case)
        push!(get!(case_segments, case, Tuple{String,Int,Int}[]), (String(rows[k, 2]), parse(Int, rows[k, 3]), parse(Int, rows[k, 4])))
    end

    modes = ["curve", "split", "splitdet", "cloud"]
    variants_all = String[]
    for m in modes, mp in maps
        push!(variants_all, "$(m)_$(mp)")
    end
    classes = ["flow", "cylinder", "seam", "seam_arc_to_cyl", "seam_cyl_to_arc", "jump", "corner_fill", "other"]

    seg_io = open(joinpath(out, "segment_audit.csv"), "w")
    seg_hdr = ["case", "segment_id", "start", "length", "n_samples_lift", "dim", "stride", "boxsize", "sb_radius", "C", "beta1_Y", "unit",
        "bound_segment", "bound_segment_package", "argmax_edge", "argmax_class", "position_part_at_argmax", "direction_part_at_argmax", "position_part_max", "direction_part_max",
        "bound_lift_package"]
    for c in classes
        append!(seg_hdr, ["n_$c", "max_$c", "pos_at_max_$c", "dir_at_max_$c", "posmax_$c", "dirmax_$c"])
    end
    append!(seg_hdr, ["first_grid_radius_above_bound", "first_ext_radius_above_bound", "stored_births"])
    for v in variants_all
        push!(seg_hdr, "births_$v")
    end
    append!(seg_hdr, ["curve_literal_equals_stored", "package_check_births", "package_equals_stored", "package_equals_curve_literal",
        "n_consec_nonzero_annotation", "max_len_consec_nonzero_annotation", "n_consec_dropped_box", "n_consec_fix_edge", "n_consec_boxdist_ge2", "n_consec_not_path",
        "splitdet_available", "edge_max", "n_edges_case"])
    println(seg_io, join(seg_hdr, ","))

    rad_io = open(joinpath(out, "radius_audit.csv"), "w")
    rad_hdr = ["case", "segment_id", "start", "length", "label", "radius", "bound_segment", "margin_radius_minus_bound", "below_bound",
        "package_violations_segment", "n_pairs_segment", "package_violations_lift", "n_pairs_lift"]
    for c in classes
        push!(rad_hdr, "violations_$c")
    end
    push!(rad_hdr, "stored_rank")
    for v in variants_all
        push!(rad_hdr, "rank_$v")
        push!(rad_hdr, "tie_$v")
    end
    append!(rad_hdr, ["first_grid_radius_above_bound", "stored_rank_at_first_grid_above", "first_ext_radius_above_bound"])
    for v in variants_all
        push!(rad_hdr, "rank_at_first_ext_above_$v")
    end
    println(rad_io, join(rad_hdr, ","))

    grid_ios = Dict{String,IO}()
    grid_io(v) = get!(grid_ios, v) do
        io = open(joinpath(out, "rank_grid_$v.csv"), "w")
        println(io, "case,segment_id," * join((@sprintf("%.6f", r) for r in grid), ","))
        io
    end

    n_seg = 0; n_curve_eq = 0; n_grid_cells = 0; n_grid_diff = 0; n_pkg = 0; n_pkg_eq_stored = 0; n_pkg_eq_curve = 0
    curve_mismatch_examples = Any[]
    variants_present = Set{String}()
    total_edges = 0
    case_timing = Dict{String,Float64}()
    for case in case_order
        tc = time()
        M = load_lift_e1(o["clouds-dir"], case, unit)
        N = size(M, 2)
        dim = size(M, 1)
        X = @view M[1:2, :]; TX = @view M[3:4, :]
        cls, sub = read_edge_classes(joinpath(o["edges-dir"], "$(case)_edges.csv"), N - 1)
        detfile = isempty(o["detect-dir"]) ? "" : joinpath(o["detect-dir"], "$(case)_detected_edges.csv")
        has_det = !isempty(detfile) && isfile(detfile)
        detcls = has_det ? read_edge_classes(detfile, N - 1)[1] : fill("", N - 1)
        dc = [metric(@view(M[:, k]), @view(M[:, k+1])) for k in 1:N-1]
        posp = [norm(@view(X[:, k]) .- @view(X[:, k+1])) for k in 1:N-1]
        dirp = [(C / unit) * norm(@view(TX[:, k]) .- @view(TX[:, k+1])) for k in 1:N-1]
        tr_full = RefinedEquidistantTrajectory(M)
        bound_lift_pkg = max_consecutive_distance(tr_full, metric)
        @assert isapprox(bound_lift_pkg, maximum(dc); atol=1e-14, rtol=0)
        open(joinpath(out, "consecutive", "$(case).csv"), "w") do io
            println(io, "edge_index,i,j,class,subclass,d_C,position_part,direction_part,detected_class")
            for k in 1:N-1
                println(io, "$k,$k,$(k+1),$(cls[k]),$(sub[k]),$(unit * dc[k]),$(unit * posp[k]),$(unit * dirp[k]),$(detcls[k])")
            end
        end

        segs = case_segments[case]
        nU = maximum(s + L - 1 for (_, s, L) in segs)
        bound_lift_orig = unit * bound_lift_pkg
        first_ext(b) = (floor(b / ext_step) + 1) * ext_step
        emax_orig = max(r_max, first_ext(bound_lift_orig) + ext_step)
        emax = emax_orig / unit * (1 + 1e-12)

        # global edge list on samples 1:nU: consecutive edges first, then pairs with d <= emax
        EI = Int32[]; EJ = Int32[]; EL = Float64[]
        for k in 1:nU-1
            push!(EI, k); push!(EJ, k + 1); push!(EL, dc[k])
        end
        for j in 1:nU, i in 1:j-2
            dij = metric(@view(M[:, i]), @view(M[:, j]))
            if dij <= emax
                push!(EI, i); push!(EJ, j); push!(EL, dij)
            end
        end
        nE = length(EI)
        total_edges += nE
        Amap = Dict(m => zeros(Int, beta, nE) for m in maps)
        mappedm = Dict(m => trues(nE) for m in maps)
        for e in 1:nE
            p = M[:, EI[e]]; q = M[:, EJ[e]]
            for m in maps
                try
                    ch = m === :literal ? CS.map_edge_to_cubes(cs, p, q) : edge_chain(cs, p, q, :corrected)
                    a = CS.annotate_chain(car, ch)
                    for t in 1:beta
                        Amap[m][t, e] = mod(Int(a[t]), prime)
                    end
                catch err
                    mappedm[m][e] = false
                end
            end
        end
        for m in maps
            nun = count(!, mappedm[m])
            nun > 0 && @warn "$case: $nun edges could not be mapped with the $m map; left out"
        end
        # consecutive repair statistics with the first map
        m0 = maps[1]
        rep = [edge_repair(cs, car, M[:, k], M[:, k+1], m0) for k in 1:nU-1]
        notpath = [begin
            ch = m0 === :literal ? CS.map_edge_to_cubes(cs, M[:, k], M[:, k+1]) : edge_chain(cs, M[:, k], M[:, k+1], :corrected)
            !chain_has_endpoint_boundary(cs, car, M[:, k], M[:, k+1], ch)
        end for k in 1:nU-1]

        # filtrations and births
        U = DSU(N, beta)
        births = Dict{String,Dict{String,Vector{Float64}}}()
        for mode in modes, mp in maps
            mode == "splitdet" && !has_det && continue
            vname = "$(mode)_$(mp)"
            push!(variants_present, vname)
            F = Vector{Float64}(undef, nE)
            for e in 1:nE
                if e <= nU - 1
                    k = e
                    F[e] = mode == "curve" ? 0.0 :
                           mode == "split" ? ((cls[k] == "flow" || cls[k] == "cylinder") ? 0.0 : EL[e]) :
                           mode == "splitdet" ? (detcls[k] == "flow" ? 0.0 : EL[e]) : EL[e]
                else
                    F[e] = EL[e]
                end
            end
            perm = sortperm(F)
            A = Amap[Symbol(mp)]; mapped = mappedm[Symbol(mp)]
            bd = Dict{String,Vector{Float64}}()
            for (sid, s, L) in segs
                bl = segment_births(U, perm, F, EI, EJ, A, mapped, s, s + L - 1, beta, prime, emax)
                bd[sid] = unit .* bl
            end
            births[vname] = bd
        end

        # package objects for the direct check, as the driver
        ts = TrajectorySpace(RefinedEquidistantTrajectory(M), cs, metric, pkg_r_max)

        for (sid, s, L) in segs
            n_seg += 1
            ks = s:(s+L-2)
            bseg = maximum(dc[ks]); kmax = ks[argmax(dc[ks])]
            tr_seg = RefinedEquidistantTrajectory(M[:, s:s+L-1])
            bseg_pkg = max_consecutive_distance(tr_seg, metric)
            @assert bseg_pkg == bseg
            bseg_o = unit * bseg
            fa_grid = let a = filter(r -> r > bseg_o, grid); isempty(a) ? nothing : minimum(a) end
            fa_ext = first_ext(bseg_o)
            st = get(stored, (case, sid), nothing)
            st === nothing && error("no stored births for $case $sid")
            cl = births["curve_literal"][sid]
            cl_cut = filter(<=(r_max), cl)
            eq = length(cl_cut) == length(st) && all(isapprox.(cl_cut, st; atol=1e-12, rtol=1e-9))
            eq && (n_curve_eq += 1)
            if !eq && length(curve_mismatch_examples) < 30
                push!(curve_mismatch_examples, Dict("case" => case, "segment" => sid, "curve_literal" => cl_cut, "stored" => st))
            end
            # grid comparison against the stored rank_grid
            sg = stored_grid[(case, sid)]
            for (gi, r) in enumerate(grid)
                n_grid_cells += 1
                count(<=(r), cl) == sg[gi] || (n_grid_diff += 1)
            end
            # package check
            pk = ""; pk_eq_st = ""; pk_eq_cu = ""
            if sid in pkcheck
                sig = cycling_signature(ts, s:(s+L-1), pkg_r_max; field=CS.FF{prime})
                pb = unit .* collect(Float64, sig.birth_vector)
                n_pkg += 1
                e1 = length(pb) == length(st) && all(isapprox.(pb, st; atol=1e-12, rtol=1e-9))
                e2 = length(pb) == length(cl_cut) && all(isapprox.(pb, cl_cut; atol=1e-12, rtol=1e-9))
                e1 && (n_pkg_eq_stored += 1); e2 && (n_pkg_eq_curve += 1)
                pk = fmtv(pb); pk_eq_st = string(e1); pk_eq_cu = string(e2)
            end
            # per-class maxima
            vals = Any[case, sid, s, L, N, dim, 1, boxsize, sb_radius, C, beta, unit,
                bseg_o, unit * bseg_pkg, kmax, cls[kmax], unit * posp[kmax], unit * dirp[kmax], unit * maximum(posp[ks]), unit * maximum(dirp[ks]),
                bound_lift_orig]
            for c in classes
                idx = c in ("seam_arc_to_cyl", "seam_cyl_to_arc") ? [k for k in ks if sub[k] == c] : [k for k in ks if cls[k] == c]
                if isempty(idx)
                    append!(vals, [0, "", "", "", "", ""])
                else
                    km = idx[argmax(dc[idx])]
                    append!(vals, [length(idx), unit * dc[km], unit * posp[km], unit * dirp[km], unit * maximum(posp[idx]), unit * maximum(dirp[idx])])
                end
            end
            append!(vals, [fmtb(fa_grid), fa_ext, fmtv(st)])
            for v in variants_all
                push!(vals, haskey(births, v) ? fmtv(births[v][sid]) : "")
            end
            A0 = Amap[m0]
            nz = [k for k in ks if any(!=(0), A0[:, k])]
            append!(vals, [eq, pk, pk_eq_st, pk_eq_cu, length(nz), isempty(nz) ? "" : unit * maximum(dc[nz]),
                count(k -> rep[k].n_dropped > 0, ks), count(k -> rep[k].n_fix > 0, ks), count(k -> rep[k].boxdist >= 2, ks), count(k -> notpath[k], ks),
                has_det, emax_orig, nE])
            println(seg_io, join(vals, ","))

            # grids
            for v in variants_all
                haskey(births, v) || continue
                println(grid_io(v), "$case,$sid," * join((count(<=(r), births[v][sid]) for r in grid), ","))
            end

            # reported radii
            for (label, rho) in get(radii_rep, (case, sid), Tuple{String,Float64}[])
                rp = rho / unit
                pv_seg = curve_hypothesis_violations(tr_seg, metric, rp)
                pv_lift = curve_hypothesis_violations(tr_full, metric, rp)
                per = Int[]
                for c in classes
                    idx = c in ("seam_arc_to_cyl", "seam_cyl_to_arc") ? [k for k in ks if sub[k] == c] : [k for k in ks if cls[k] == c]
                    push!(per, count(k -> dc[k] >= rp, idx))
                end
                @assert sum(per[[1, 2, 3, 6, 7, 8]]) == pv_seg
                rv = Any[case, sid, s, L, label, rho, bseg_o, rho - bseg_o, !(rho > bseg_o), pv_seg, L - 1, pv_lift, N - 1]
                append!(rv, per)
                push!(rv, count(<=(rho), st))
                for v in variants_all
                    if haskey(births, v)
                        b = births[v][sid]
                        push!(rv, count(<=(rho), b))
                        push!(rv, any(x -> abs(x - rho) <= 1e-12 * max(1.0, abs(rho)), b))
                    else
                        append!(rv, ["", ""])
                    end
                end
                append!(rv, [fmtb(fa_grid), fa_grid === nothing ? "" : count(<=(fa_grid), st), fa_ext])
                for v in variants_all
                    push!(rv, haskey(births, v) ? count(<=(fa_ext), births[v][sid]) : "")
                end
                println(rad_io, join(rv, ","))
            end
        end
        flush(seg_io); flush(rad_io)
        case_timing[case] = time() - tc
        @printf("%-32s N=%5d edges=%8d bound_lift=%.5g emax=%.4g det=%s (%.1f s)\n", case, N, nE, bound_lift_orig, emax_orig, has_det, case_timing[case])
        flush(stdout)
    end
    close(seg_io); close(rad_io)
    for io in values(grid_ios); close(io); end
    summary = Dict("label" => o["label"], "stored_dir" => o["stored-dir"], "space" => joinpath(o["space-dir"], o["space-base"]),
        "n_boxes_Y" => size(boxes, 2), "beta1_Y" => beta, "boxes_equal_stored" => boxes_equal,
        "boxsize" => boxsize, "sb_radius" => sb_radius, "C" => C, "unit" => unit, "package_boxsize" => pkg_boxsize,
        "package_metric_C" => C / unit, "r_max" => r_max, "field" => prime, "rescale_positions" => rescale,
        "edge_maps" => string.(maps), "variants" => sort(collect(variants_present)),
        "n_cases" => length(case_order), "n_segments" => n_seg, "n_edges_total" => total_edges,
        "validation" => Dict("curve_literal_equals_stored_births" => n_curve_eq, "segments" => n_seg,
            "grid_cells_compared" => n_grid_cells, "grid_cells_differing" => n_grid_diff,
            "package_checked" => n_pkg, "package_equals_stored" => n_pkg_eq_stored, "package_equals_curve_literal" => n_pkg_eq_curve,
            "curve_mismatch_examples" => curve_mismatch_examples),
        "seconds_total" => time() - t_start, "seconds_per_case" => case_timing,
        "convention" => "radii in the original unit; rank at r = #births <= r; package_violations = curve_hypothesis_violations(tr, d, r / unit) = #{k : d(p_k, p_k+1) >= r}; below_bound = (r <= largest consecutive d_C of the segment)")
    write_json(joinpath(out, "run_summary.json"), summary)
    println("validation: curve_literal equals stored births on $n_curve_eq / $n_seg segments; grid cells differing $n_grid_diff / $n_grid_cells; package check $n_pkg segments, equals stored $n_pkg_eq_stored, equals curve $n_pkg_eq_curve")
    println("total $(round(time() - t_start, digits=1)) s")
end

main(ARGS)
