# Shared helpers of the curve hypothesis audit (T1, T3). Read-only use of CyclingSignatures.jl.

using CyclingSignatures
using DelimitedFiles
using LinearAlgebra
using Printf

const CS = CyclingSignatures

function parse_cli(args, defaults::Dict{String,String})
    opts = copy(defaults)
    i = 1
    while i <= length(args)
        a = args[i]
        startswith(a, "--") || error("Unknown positional argument: $a")
        key = a[3:end]
        haskey(opts, key) || error("Unknown argument: --$key")
        i == length(args) && error("--$key requires a value")
        opts[key] = args[i+1]
        i += 2
    end
    return opts
end

parse_floats(s::AbstractString) = isempty(strip(s)) ? Float64[] : parse.(Float64, split(strip(s), ","))

function parse_bool(s::AbstractString)
    t = lowercase(strip(s))
    t in ("1", "true", "yes") && return true
    t in ("0", "false", "no") && return false
    error("Cannot parse Bool from '$s'")
end

"""
    load_lift(pos_csv, tan_csv, stride)

Reads the lift exactly as the drivers do (space-delimited, tangents normalized to unit
Euclidean norm), then applies the stride `X[:, 1:stride:end]` as run_signatures.jl does.
"""
function load_lift(pos_csv::AbstractString, tan_csv::AbstractString, stride::Int)
    X = Matrix(transpose(readdlm(pos_csv, ' ', Float64)))
    TX = Matrix(transpose(readdlm(tan_csv, ' ', Float64)))
    size(X) == size(TX) || error("positions/tangents shape mismatch")
    for i in 1:size(TX, 2)
        @views TX[:, i] ./= norm(TX[:, i])
    end
    return X[:, 1:stride:end], TX[:, 1:stride:end]
end

"""
    read_edge_classes(path, n_edges)

Edge-class CSV written by edge_classes.py (edge_index,i,j,class,subclass). Returns
(class, subclass) vectors indexed by the consecutive pair (k, k+1) after the stride.
"""
function read_edge_classes(path::AbstractString, n_edges::Int)
    cls = fill("unknown", n_edges)
    sub = fill("", n_edges)
    isempty(path) && return cls, sub
    lines = readlines(path)
    hdr = split(lines[1], ",")
    ii = findfirst(==("i"), hdr); jj = findfirst(==("j"), hdr)
    ci = findfirst(==("class"), hdr); si = findfirst(==("subclass"), hdr)
    count = 0
    for ln in lines[2:end]
        isempty(strip(ln)) && continue
        f = split(ln, ",")
        i = parse(Int, f[ii]); j = parse(Int, f[jj])
        j == i + 1 || error("edge-class file: non-consecutive pair ($i,$j)")
        1 <= i <= n_edges || error("edge-class file: index $i out of range 1:$n_edges")
        cls[i] = String(f[ci])
        sub[i] = si === nothing || si > length(f) ? "" : String(f[si])
        count += 1
    end
    count == n_edges || error("edge-class file has $count edges, the strided lift has $n_edges")
    return cls, sub
end

"""
    read_segment_starts(path)

Stored *_segment_starts.csv (segment_length,run_index,start_index). Returns the sorted
lengths and a Dict length => starts in run order.
"""
function read_segment_starts(path::AbstractString)
    M = readdlm(path, ',', Int; skipstart=1)
    d = Dict{Int,Vector{Tuple{Int,Int}}}()
    for r in eachrow(M)
        push!(get!(d, r[1], Tuple{Int,Int}[]), (r[2], r[3]))
    end
    lens = sort(collect(keys(d)))
    starts = Dict(L => [s for (_, s) in sort(d[L])] for L in lens)
    return lens, starts
end

"""
    read_radius_grid(heatmap_csv)

First column of a stored rank heatmap (the radius grid of the stored run).
"""
function read_radius_grid(path::AbstractString)
    lines = readlines(path)
    return [parse(Float64, split(ln, ",")[1]) for ln in lines[2:end] if !isempty(strip(ln))]
end

"""
    read_birth_summary(path)

Stored *_birth_summary.csv (segment_length,run_index,rank,"b1;b2;..."). Returns a Dict
(length, run) => births.
"""
function read_birth_summary(path::AbstractString)
    d = Dict{Tuple{Int,Int},Vector{Float64}}()
    for ln in readlines(path)[2:end]
        isempty(strip(ln)) && continue
        f = split(ln, ",", limit=4)
        L = parse(Int, f[1]); r = parse(Int, f[2])
        b = strip(f[4], ['"', ' '])
        d[(L, r)] = isempty(b) ? Float64[] : parse.(Float64, split(b, ";"))
    end
    return d
end

# ---------------------------------------------------------------------------
# edge maps into Y
# ---------------------------------------------------------------------------
"""
    sb_box(cs, x)

Box of a point of the sphere bundle, exactly as edge_boxes(::SBCubicalComparisonSpace, ...)
and sb_cubical_vr_comparison_space_via_cover compute it.
"""
function sb_box(cs, x)
    d = div(length(x), 2)
    nrm = norm(@view(x[d+1:end]), Inf)
    b = Vector{Int}(undef, 2d)
    for i in 1:d
        b[i] = round(Int, x[i] / cs.boxsize)
        b[d+i] = round(Int, cs.sb_radius / nrm * x[d+i])
    end
    return b
end

"""
    edge_boxes_literal(cs, x1, x2)

The package's own edge_boxes(::SBCubicalComparisonSpace, x1, x2). For endpoint boxes at
Chebyshev distance >= 2 it calls edge_boxes_sphere_bundle with the positions NOT divided by
boxsize (comparison-space.jl line 434), so the position coordinates of the returned boxes are
round(p) instead of round(p / boxsize) whenever boxsize != 1.
"""
edge_boxes_literal(cs, x1, x2) = CS.edge_boxes(cs, x1, x2)

"""
    edge_boxes_corrected(cs, x1, x2)

Same as the package's edge_boxes(::SBCubicalComparisonSpace, ...) except that, in the branch of
box distance >= 2, the positions are divided by cs.boxsize before calling the package's
edge_boxes_sphere_bundle, so that the boxes are in the units of the cover.
"""
function edge_boxes_corrected(cs, x1, x2)
    d = div(length(x1), 2)
    b1 = sb_box(cs, x1); b2 = sb_box(cs, x2)
    dist = maximum(abs.(b1 .- b2))
    dist == 0 && return [b1]
    dist == 1 && return [b1, b2]
    return CS.edge_boxes_sphere_bundle(x1[1:d] ./ cs.boxsize, x2[1:d] ./ cs.boxsize,
        normalize(x1[d+1:end], Inf), normalize(x2[d+1:end], Inf), cs.sb_radius)
end

"""Chain of an edge in the nerve of Y: the package's induced_one_chain (drop, fix_edge) applied
to the literal or the corrected box list."""
function edge_chain(cs, x1, x2, map::Symbol)
    eb = map === :literal ? edge_boxes_literal(cs, x1, x2) : edge_boxes_corrected(cs, x1, x2)
    return CS.induced_one_chain(CS.carrier(cs), eb)
end

"""Boundary of a 1-chain of the nerve, as a Dict vertex => coefficient (zeros removed)."""
function chain_boundary(car, ch)
    E = car.cplx.cells[1]
    bnd = Dict{Int,Int}()
    for (e, c) in zip(ch.nzind, ch.nzval)
        v = E[e].vertices
        bnd[v[2]] = get(bnd, v[2], 0) + c
        bnd[v[1]] = get(bnd, v[1], 0) - c
    end
    filter!(kv -> kv[2] != 0, bnd)
    return bnd
end

"""True if the chain is a path from the box of x1 to the box of x2 in the nerve of Y."""
function chain_has_endpoint_boundary(cs, car, x1, x2, ch)
    b1 = sb_box(cs, x1); b2 = sb_box(cs, x2)
    cols = eachcol(car.pts)
    i1 = searchsorted(cols, b1); i2 = searchsorted(cols, b2)
    (length(i1) == 1 && length(i2) == 1) || return false
    expected = Dict{Int,Int}()
    if b1 != b2
        expected[only(i2)] = 1; expected[only(i1)] = -1
    end
    return chain_boundary(car, ch) == expected
end

# ---------------------------------------------------------------------------
# minimal JSON writer
# ---------------------------------------------------------------------------
json_str(x::Nothing) = "null"
json_str(x::Bool) = x ? "true" : "false"
json_str(x::Integer) = string(x)
json_str(x::AbstractFloat) = isfinite(x) ? repr(Float64(x)) : (isnan(x) ? "null" : (x > 0 ? "\"Inf\"" : "\"-Inf\""))
json_str(x::AbstractString) = "\"" * replace(String(x), "\\" => "\\\\", "\"" => "\\\"", "\n" => "\\n") * "\""
json_str(x::Symbol) = json_str(String(x))
json_str(x::AbstractVector) = "[" * join(json_str.(x), ",") * "]"
json_str(x::Tuple) = json_str(collect(x))
function json_str(x::AbstractDict)
    ks = sort(collect(keys(x)), by=string)
    return "{" * join([json_str(string(k)) * ":" * json_str(x[k]) for k in ks], ",") * "}"
end
function json_str(x::NamedTuple)
    return "{" * join([json_str(string(k)) * ":" * json_str(v) for (k, v) in pairs(x)], ",") * "}"
end
write_json(path, x) = open(io -> println(io, json_str(x)), path, "w")

fmt(x) = @sprintf("%.6g", x)
