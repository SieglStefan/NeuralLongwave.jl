### Run
###
### Runs the tasks of one stage of a setup or experiment file (on the HPC one SLURM array index = one task):
###
###     julia --project=. scripts/run.jl <group> <series> <stage> [tasks]
###     julia --project=. scripts/run.jl <group> <series> --list
###
###     <group> <series>    setup OBLW / setup ABR          -> scripts/setup/<series>.jl
###                         exp_D 02_NLW_BiRNN_..._offline  -> scripts/experiments/<group>/<series>.jl
###     <stage>             a stage of the file (setup: its steps, experiment: training, weather, climate, timing),
###                         or all (every stage in order, experiments without climate)
###     [tasks]             3, 0-3 or all (default), numbered from 0 as printed by --list
###
### On the HPC use launch.sh, it submits the array jobs (and chains the stages with dependencies):
###     bash scripts/launch.sh exp_D 02_NLW_BiRNN_relflux_offline weather 1-5
###
### In the REPL (with Revise):
###     ENV["JOB"] = "setup OBLW all"; include("scripts/run.jl")





### Load packages
using Revise
using NeuralLongwave
using SpeedyWeather
using Lux
using Dates
using Random
using LinearAlgebra





### Job arguments (command line, or ENV["JOB"] in the REPL)

USAGE = "Usage: julia --project=. scripts/run.jl <group> <series> <stage>|--list [tasks]"
job_args = isempty(ARGS) ? split(get(ENV, "JOB", "")) : ARGS
length(job_args) >= 3 || error(USAGE)

job_group, job_series, job_stage = String(job_args[1]), String(job_args[2]), String(job_args[3])
job_tasks = length(job_args) >= 4 ? String(job_args[4]) : "all"


# Task selection: "3", "0-3" or "all"
function task_range(spec, n_tasks)
    spec == "all" && return 0:n_tasks-1
    parts = parse.(Int, split(spec, "-"))
    return length(parts) == 1 ? (parts[1]:parts[1]) : (parts[1]:parts[2])
end

# Short label of a task config (raw data tasks are one trajectory each)
task_label(c) = haskey(c, :traj) ? "$(c.unit) / traj $(c.traj)" : c.unit





### Common settings, stage functions and the setup / experiment file (defines PLAN)

include(joinpath(@__DIR__, "common.jl"))

include(joinpath(@__DIR__, "stages", "raw_data.jl"))
include(joinpath(@__DIR__, "stages", "derive.jl"))
include(joinpath(@__DIR__, "stages", "training.jl"))
include(joinpath(@__DIR__, "stages", "weather.jl"))
include(joinpath(@__DIR__, "stages", "climate.jl"))
include(joinpath(@__DIR__, "stages", "timing.jl"))

job_file = job_group == "setup" ? joinpath(@__DIR__, "setup", job_series * ".jl") :
                                  joinpath(@__DIR__, "experiments", job_group, job_series * ".jl")
isfile(job_file) || error("No file $(job_file)")
include(job_file)





### List the plan (launch.sh reads the PLAN lines: stage, number of tasks, stage it waits for)

if job_stage == "--list"

    for (stage, s) in pairs(PLAN)
        println("PLAN $(stage) $(length(s.tasks)) $(something(s.after, "-"))")
        for (i, configs) in enumerate(s.tasks)
            println("    ", lpad(i - 1, 3), "  ", join(task_label.(configs), ", "))
        end
    end





### Run the selected tasks

else

    # all: every stage in order (experiments without climate, as in launch.sh)
    run_stages = job_stage != "all"     ? [Symbol(job_stage)] :
                 job_group == "setup"   ? collect(keys(PLAN)) :
                                          [s for s in keys(PLAN) if s !== :climate]

    for stage in run_stages

        haskey(PLAN, stage) || error("$(job_group)/$(job_series) has no stage $(stage) - it has $(keys(PLAN))")
        (; kind, tasks) = PLAN[stage]

        for i in task_range(job_tasks, length(tasks))

            0 <= i < length(tasks) || error("Task $(i) out of range - stage $(stage) has $(length(tasks)) tasks")
            configs = tasks[i + 1]
            job = (; group = job_group, series = job_series, stage, task = i)

            if kind === :timing

                # ONE job times all units of the task (interleaved, so they share the machine state)
                stage_timing(configs, job)

            else

                # Usually one config, several share one Julia session (e.g. one Enzyme compilation)
                for c in configs
                    print_unit_config(c, (;); title = "$(stage) $(i): $(job_group) / $(job_series) / $(task_label(c))")

                    kind === :raw_data && stage_raw_data(c, job)
                    kind === :derive   && stage_derive(c, job)
                    kind === :training && stage_training(c, job)
                    kind === :weather  && stage_weather(c, job)
                    kind === :climate  && stage_climate(c, job)
                end
            end
        end
    end
end
