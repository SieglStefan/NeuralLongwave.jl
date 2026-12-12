### Common settings and helpers of every setup and experiment file
###
### Included by run.jl before the setup / experiment file:
###     - 1) Targets            constants of the target schemes, shared by every stage
###     - 2) Restart states     which (run, season) restart states training and evaluation use
###     - 3) Evaluation         the evaluation protocol (weather, climate, timing) per target, identical for every experiment
###     - 4) Setup defaults     defaults of the raw data and derive tasks of the setup files
###     - 5) Plan helpers       turn a setup / experiment file into the stages and tasks run.jl runs










### 1) Targets

# Constants of the target schemes (the target itself, the baselines and the emulators use them)
#   - co2:  CO2 concentration of the SW model in ppm, nothing = no greenhouse gases (OBLW does not use CO2)
TARGETS = (;

    OBLW = (;
        target_type = :OBLW,        # recipe of the target scheme
        em_ocean    = 0.98f0,       # ocean emissivity
        em_land     = 0.98f0,       # land emissivity
        co2         = nothing,      # no CO2 in the model
    ),

    ABR = (;
        target_type = :ABR,         # recipe of the target scheme (AnalyticBandLongwave, NumericalRadiation)
        em_ocean    = 1f0,          # ocean emissivity (ABR default)
        em_land     = 1f0,          # land emissivity (ABR default)
        co2         = 280f0,        # preindustrial CO2 in ppm (an ABR dataset sets its own level)
    ),
)










### 2) Restart states (OBLW)
###
### A restart state is (run, season), derived by scripts/setup/OBLW.jl:
###     - run       one of the 7 independent 10-year spinup runs (1-7)
###     - season    one of 13 states from the last year of that run, 4 weeks apart (1-13)
###
### The split is by run, so no evaluation ever starts from the climate a training run saw:
###     - run  1        setup studies (error growth) and validation of online training
###     - runs 2-3      training   (offline training data, online training)
###     - runs 4-7      evaluation (weather reference, climate rollouts, timing)
### (ABR has its own runs per CO2 level, see scripts/setup/ABR.jl)

# Training: all seasons of runs 2-3
TRAIN_RESTARTS = [(run, season) for season in 1:13 for run in 2:3]

# Evaluation: every second season of runs 4-7
EVAL_RESTARTS  = [(run, season) for season in 1:2:11 for run in 4:7]

# Validation of online training: three seasons of run 1 (neither trained on nor evaluated)
VAL_RESTARTS   = [(1, season) for season in (1, 5, 9)]





### 2b) Restart states (ABR, DRAFT - CO2 design still open)
###
### ABR has 5 spinup runs PER CO2 level, numbered through: run = (level index - 1) * 5 + k
###     - k = 1         setup studies and validation of online training
###     - k = 2-3       training
###     - k = 4-5       evaluation
### A rollout from a restart state must run at the CO2 level of that state (TARGET.co2)!

# CO2 levels of the ABR data (level name -> CO2 in ppm)
ABR_CO2 = (; co2_0280 = 280f0, co2_0560 = 560f0, co2_1120 = 1120f0)
ABR_N_RUNS = 5

# Run number of spinup run k of a CO2 level
abr_run(level::Symbol, k) = (findfirst(==(level), keys(ABR_CO2)) - 1) * ABR_N_RUNS + k

# Restart states of one CO2 level and role
abr_eval_restarts(level)  = [(abr_run(level, k), season) for season in (1, 7) for k in 4:5]










### 3) Evaluation protocol
###
### Every experiment of a target is evaluated with the SAME settings (comparability), so they live here
### and not in the experiment files. The reference runs of the target (scripts/setup/<TARGET>.jl) use them too.
###     - weather:  short rollouts, scored POINTWISE against the reference raw data at matched lead times
###     - climate:  long rollouts from restart states, reduced to drift curves and yearly mean maps
###     - timing:   runtime of every scheme relative to the first one (one job for all units)

EVAL_OBLW = (;

    weather = (;
        seed           = 7000,                  # used seed for rng
        overwrite      = true,                  # whether existing files are overwritten
        truncation     = 32,                    # truncation of the spectral grid
        nlayers        = 8,                     # number of vertical layers

        raw_scheme     = "OBLW",                # reference raw data: data/raw_data/<raw_scheme>/<raw_series>/<raw_unit>/
        raw_series     = "03_reference",
        raw_unit       = "weather",             # (sampled without precession, so lead times match exactly)
        trajs          = 1:2,                   # reference trajectories to start from
        probes         = WEATHER_PROBES,        # fields the rollout is judged on
        horizon_days   = 14,                    # forecast length in days
        n_starts       = 26,                    # number of start states PER reference trajectory
        field_days     = [1, 3, 7, 14],         # lead days for which entire fields are stored
    ),

    climate = (;
        seed           = 7000,                  # used seed for rng (perturbation of the noise floor run)
        overwrite      = true,                  # whether existing files are overwritten
        truncation     = 32,                    # truncation of the spectral grid
        nlayers        = 8,                     # number of vertical layers
        model_type     = PrimitiveWetModel,     # SW model

        restart_scheme = "OBLW",                # restart states: data/restart_states/<restart_scheme>/<restart_unit>/
        restart_unit   = "default",
        restarts       = EVAL_RESTARTS,         # (run, season) restart states: one trajectory each
        probes         = CLIMATE_PROBES,        # fields the rollout is judged on
        n_years        = 7,                     # rollout length in years (one mean map per year, year 1:2 = adjustment)
        year_days      = 366,                   # length of one averaging "year" in days (shorter only for tests)
        sample_hours   = 24f0,                  # nominal sampling cadence in hours
        phase_shift    = -1,                    # precessing through the diurnal cycle (true 24 h means)
        fac_pert_T     = 0f0,                   # start state perturbation (climate noise floor: 0.02)
    ),

    timing = (;
        seed           = 7100,                  # used seed for rng
        overwrite      = true,                  # whether an existing timing.jld2 is overwritten
        truncation     = 32,                    # truncation of the spectral grid
        nlayers        = 8,                     # number of vertical layers
        model_type     = PrimitiveWetModel,     # SW model

        restart_scheme = "OBLW",                # start state, every scheme starts from the same one
        restart_unit   = "default",
        restart        = (4, 1),                # (run, season), an evaluation restart

        n_warmup       = 10,                    # untimed sweeps + steps per scheme before timing
        n_sweep_rounds = 1000,                  # timed sweeps per scheme
        n_step_rounds  = 200,                   # timed full timesteps per scheme
    ),
)


# ABR protocol of one CO2 level (DRAFT): as OBLW, but ABR data, 4 restarts x 3 years (ABR is ~13x slower)
#   - the CO2 of the model comes from TARGET.co2, it must match the level
EVAL_ABR(level::Symbol) = (;
    weather = merge(EVAL_OBLW.weather, (; raw_scheme = "ABR", raw_unit = "weather_$(level)")),
    climate = merge(EVAL_OBLW.climate, (; restart_scheme = "ABR", restarts = abr_eval_restarts(level), n_years = 3)),
    timing  = merge(EVAL_OBLW.timing,  (; restart_scheme = "ABR", restart = (abr_run(level, 4), 1))),
)










### 4) Setup defaults

# Raw data trajectory (one task = one trajectory), a setup file adds scheme and TARGET
SETUP_RAW = (;
    series       = "",                      # series of the raw data
    unit         = "",                      # unit of the raw data
    traj         = 1,                       # trajectory number
    data_type    = :general,                # label stored with the data (:general, :training or :evaluation)
    seed         = 0,                       # seed of the perturbation
    overwrite    = true,                    # whether an existing trajectory file is overwritten

    truncation   = 32,                      # truncation of the spectral grid
    nlayers      = 8,                       # number of vertical layers
    model_type   = PrimitiveWetModel,       # SW model

    start        = :default,                # (run, season) restart state, or :default (SW default initial state)
    restart_unit = "default",               # unit of the restart states (data/restart_states/<scheme>/<restart_unit>/)
    t_spinup     = Day(0),                  # spinup time before sampling
    start_date   = DateTime(2000, 1, 1),    # sampling start date (start = :default only)

    sim_days     = 365,                     # number of sampled days
    sample_hours = 24f0,                    # nominal sampling cadence in hours (24 = one state per day)
    phase_shift  = 0,                       # shift of steps from the nominal cadence (-1: precessing through the diurnal cycle)
    offset_hours = 0f0,                     # offset of the first sample in hours

    fac_pert_T   = 2f0,                     # additive perturbation factor for temperature
    fac_pert_q   = 0.2f0,                   # multiplicative perturbation factor for humidity
)

# Derived artifacts of raw data (see scripts/stages/derive.jl), a setup file adds scheme
SETUP_DERIVE = (;
    series         = "",                    # series of the raw data
    unit           = "",                    # results/<scheme>/<unit>/ of the analysis steps
    overwrite      = true,                  # whether an existing results folder is overwritten
    steps          = (),                    # derive steps, run in this order

    raw_unit       = "",                    # one raw unit (restart_states, global_means, rmse_caps, column_io)
    raw_units      = String[],              # several raw units (error_growth)
    trajs          = 1:1,                   # trajectories of the raw data used (restart_states: the runs)

    restart_unit   = "default",             # unit of the restart states
    n_keep         = 13,                    # seasons per run (13 x 4 weeks = one year)
    stride         = 4,                     # raw samples between two restart states

    probes         = (:T, :olw, :slwd, :imb_TOA),   # probed fields (global_means, rmse_caps, error_growth)
    day_min        = 3*365,                 # rmse_caps: tail (day > day_min) the saturated RMSE is averaged over

    column_io_unit = "training_data",       # unit of the column IO dataset
    zscore_unit    = "default",             # unit of the zscore statistics
    zscore_forms   = (; linear = LinearOutput(), planck = PlanckOutput()),    # output forms fitted per column
)










### 5) Plan helpers
###
### run.jl runs a PLAN: (; stage = (; kind, after, tasks), ...) in this order
###     - kind:     which stage function runs it (:raw_data, :derive, :training, :weather, :climate, :timing)
###     - after:    stage that must have finished first (SLURM dependency of launch.sh), or nothing
###     - tasks:    one entry per array index, each a VECTOR of configs run in one Julia session
###                 (usually one config, timing gets all of them at once)



# Names of the trained units (a baseline is a unit with a baseline recipe, it is not trained)
trained(units) = [name for name in keys(units) if !haskey(units[name], :baseline)]



# Plan of an experiment file
#   - training:     TRAINING defaults, overwritten by the unit (an unknown key is an error)
#   - evaluation:   the evaluation protocol EVAL of the target, only the baseline recipe comes from the unit
#   - tasks:        a unit name (one job), or a vector of unit names (one job running them one after another)
function experiment_plan(; TARGET, TRAINING, EVAL, UNITS, TASKS)

    # One config of a unit in a stage
    function config(stage, name)
        haskey(UNITS, name) || error("Task $(name) of stage $(stage) is no unit - units are $(keys(UNITS))")
        u = UNITS[name]

        if stage === :training
            haskey(u, :baseline) && error("Baseline $(name) can not be trained!")
            return merge(checked_merge(TRAINING, u), (; unit = string(name)))
        else
            return (; EVAL[stage]..., TARGET..., unit = string(name), baseline = get(u, :baseline, nothing))
        end
    end

    # One task: a single unit or several units in one job
    task(stage, entry) = [config(stage, name) for name in (entry isa Symbol ? [entry] : entry)]

    # Stages in their order, evaluation waits for the training (if it is in the plan)
    after(stage) = stage !== :training && haskey(TASKS, :training) ? :training : nothing

    for stage in keys(TASKS)
        stage in (:training, :weather, :climate, :timing) ||
            error("Unknown stage $(stage) - an experiment has training, weather, climate and timing")
    end

    return (; (stage => (; kind = stage, after = after(stage), tasks = [task(stage, e) for e in TASKS[stage]])
               for stage in keys(TASKS))...)
end



# Plan of a setup file: the switched on steps in their order, each waits for the one before
function setup_plan(; STEPS, RUN)

    keys(RUN) == keys(STEPS) || error("RUN and STEPS name different steps: $(keys(RUN)) vs. $(keys(STEPS))")

    names = [name for name in keys(STEPS) if RUN[name]]
    after = [nothing; names[1:end-1]]

    return (; (name => (; kind = STEPS[name].kind, after = a, tasks = [[t] for t in STEPS[name].tasks])
               for (name, a) in zip(names, after))...)
end
