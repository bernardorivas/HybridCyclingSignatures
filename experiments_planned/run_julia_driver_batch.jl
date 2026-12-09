#!/usr/bin/env julia
#
# Run a list of Julia driver invocations in one Julia process.
#
# Each line of the jobs file has tab-separated fields: the job name, the absolute path of a driver script, and the driver arguments. For every job this wrapper sets ARGS to the driver arguments and includes the unmodified driver script in a new module, so the computation is the one that `julia <driver> <arguments>` performs. The package load and compile time is paid once per wrapper process instead of once per job.
#
# Several wrapper processes can share one jobs file. A job is claimed by creating the directory <state-dir>/<job name>.claim, which succeeds for one process only. A claimed job is never run again; to repeat a job, move its claim directory away first. For every job the wrapper writes <state-dir>/<job name>.log (the driver output) and <state-dir>/<job name>.status (status, seconds, first line of the error).
#
# Usage:
#   julia --project=period_doubling/julia experiments_planned/run_julia_driver_batch.jl <jobs.tsv> <state-dir> [<minimum available memory in GB>]

const MEMINFO = "/proc/meminfo"


function available_memory_gb()
    isfile(MEMINFO) || return Inf
    for line in eachline(MEMINFO)
        if startswith(line, "MemAvailable:")
            return parse(Float64, split(line)[2]) / 1024^2
        end
    end
    return Inf
end


function wait_for_memory(minimum_gb)
    waited = 0
    while available_memory_gb() < minimum_gb && waited < 3600
        sleep(30)
        waited += 30
    end
    return available_memory_gb()
end


function read_jobs(path)
    jobs = Tuple{String,String,Vector{String}}[]
    for line in eachline(path)
        isempty(strip(line)) && continue
        fields = String.(split(line, '\t'))
        length(fields) >= 2 || error("malformed job line: $line")
        push!(jobs, (fields[1], fields[2], fields[3:end]))
    end
    return jobs
end


function run_job(name, script, args, state_dir, minimum_gb)
    claim = joinpath(state_dir, name * ".claim")
    try
        mkdir(claim)
    catch
        return false
    end
    available = wait_for_memory(minimum_gb)
    log_path = joinpath(state_dir, name * ".log")
    status = "finished"
    message = ""
    started = time()
    open(log_path, "w") do io
        redirect_stdio(stdout=io, stderr=io) do
            try
                empty!(ARGS)
                append!(ARGS, args)
                Base.include(Module(:driver_job), script)
            catch err
                status = "failed"
                message = sprint(showerror, err)
                println(stderr, "ERROR: ", message)
                Base.show_backtrace(stderr, catch_backtrace())
                println(stderr)
            end
            flush(stdout)
            flush(stderr)
        end
    end
    seconds = time() - started
    open(joinpath(state_dir, name * ".status"), "w") do io
        println(io, "status=", status)
        println(io, "seconds=", round(seconds; digits=1))
        println(io, "available_memory_gb_at_start=", round(available; digits=1))
        println(io, "error=", replace(first(split(message, '\n')), '\r' => ""))
    end
    println("$(status) $(name) in $(round(seconds; digits=1)) s")
    flush(stdout)
    return true
end


function main(args)
    length(args) >= 2 || error("usage: run_julia_driver_batch.jl <jobs.tsv> <state-dir> [<minimum available memory in GB>]")
    jobs_path = abspath(args[1])
    state_dir = abspath(args[2])
    minimum_gb = length(args) >= 3 ? parse(Float64, args[3]) : 4.0
    mkpath(state_dir)
    jobs = read_jobs(jobs_path)
    println("jobs file: $jobs_path ($(length(jobs)) jobs)")
    flush(stdout)
    n_run = 0
    for (name, script, driver_args) in jobs
        n_run += run_job(name, script, driver_args, state_dir, minimum_gb) ? 1 : 0
    end
    println("this process ran $n_run of $(length(jobs)) jobs")
end


main(copy(ARGS))
