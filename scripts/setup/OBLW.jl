### SETUP OBLW
###
### Everything the OBLW experiments need, generated ONCE (switch the steps on in RUN):
###     spinup          7 independent spinup runs from the SW default state, 10 years     -> raw data 01_setup
###     restarts        restart states (run, season): last year of every run, 4 weeks apart -> data/restart_states/OBLW/default/
###     spinup_stats    spinup drift + RMSE between the runs (zero-skill caps)              -> results/OBLW/spinup/
###     error_runs      3 x 5 slightly perturbed copies of a restart state, 120 days        -> raw data 01_setup
###     error_growth    error growth curves of these copies (doubling time)                 -> results/OBLW/error_growth_120days/
###     train_data      4 trajectories from training restarts, 1 year, ~daily               -> raw data 02_offline
###     column_io       column IO dataset + zscore statistics                               -> data/column_io/OBLW/, data/zscore/OBLW/
###     weather_ref     weather reference: 2 trajectories from evaluation restarts, 8-hourly -> raw data 03_reference
###     climate_ref     reference climate + climate noise floor (EVAL_OBLW.climate)        -> results/OBLW/climate_ref, climate_noise
### Analysed in evaluation/OBLW/*.ipynb.
###
### Run (every switched on step is one array job, each waits for the one before):
###     bash scripts/launch.sh setup OBLW all                   all switched on steps, chained
###     bash scripts/launch.sh setup OBLW train_data            a single step (all its tasks)
###     bash scripts/launch.sh setup OBLW --list                tasks of every switched on step
###
### QUICK = true: a tiny version of every step (minutes on a laptop), written to OBLW_test instead of OBLW.
### !!! A full run OVERWRITES the data of OBLW (move the old data first if it is still needed) !!!





# Tiny version of every step for testing (q(full, quick) picks the value)
QUICK  = false
q(full, quick) = QUICK ? quick : full

# Data folder name (data/*/<SCHEME>/, results/<SCHEME>/) and the target constants
SCHEME = q("OBLW", "OBLW_test")
TARGET = TARGETS.OBLW


# Steps to run (in this order)
RUN = (;
    spinup       = false,       # 7 jobs, ~4 h each
    restarts     = false,       # 1 job,  minutes
    spinup_stats = false,       # 1 job,  minutes
    error_runs   = false,       # 15 jobs, < 1 h each
    error_growth = false,       # 1 job,  minutes
    train_data   = false,       # 4 jobs, ~30 min each
    column_io    = false,       # 1 job,  ~1 h
    weather_ref  = false,       # 2 jobs, ~30 min each
    climate_ref  = false,       # 2 jobs, ~12 h each
)










### Defaults of the steps

# Defaults of a raw data trajectory and a derive task (scripts/common.jl), for this target
RAW    = (; SETUP_RAW..., scheme = SCHEME, TARGET...)
DERIVE = (; SETUP_DERIVE..., scheme = SCHEME, n_keep = q(13, 7), stride = q(4, 1), day_min = q(3*365, 0))

# Typo-safe task constructors
raw(; kw...)    = checked_merge(RAW, (; kw...))
derive(; kw...) = checked_merge(DERIVE, (; kw...))

# Reference climate runs: the evaluation protocol of every experiment, with the target as baseline
EVAL = q(EVAL_OBLW, merge(EVAL_OBLW, (;
    climate = merge(EVAL_OBLW.climate, (; restart_scheme = SCHEME, restarts = [(4, 1), (5, 1)], n_years = 2, year_days = 3)),
)))
CLIMATE_REF = (; EVAL.climate..., TARGET..., scheme = SCHEME, unit = "", baseline = :OBLW)
climate_ref(; kw...) = checked_merge(CLIMATE_REF, (; kw...))


# Repetitions of the error growth runs (one raw unit each)
REPS_120 = ["03_error_growth_120days/r$(lpad(j, 2, '0'))" for j in 1:3]










### Steps (tasks numbered from 0 in this order)

STEPS = (;

    # Spinup runs from the SW default initial state (trajectory k = run k)
    spinup = (; kind = :raw_data, tasks = [
        raw(series = "01_setup", unit = "01_restart_states", traj = k, seed = k,
            sim_days = q(10*365, 8), sample_hours = q(7*24, 24), phase_shift = -1)
        for k in 1:q(7, 5)]),

    # Restart states (run, season) of the spinup runs
    restarts = (; kind = :derive, tasks = [
        derive(series = "01_setup", unit = "restart_states", steps = (:restart_states,),
               raw_unit = "01_restart_states", trajs = 1:q(7, 5)),
    ]),

    # Spinup drift and RMSE caps between the runs
    spinup_stats = (; kind = :derive, tasks = [
        derive(series = "01_setup", unit = "spinup", steps = (:global_means, :rmse_caps),
               raw_unit = "01_restart_states", trajs = 1:q(7, 5)),
    ]),

    # Error growth runs: 5 perturbed copies of the restart state (1, 4j)
    error_runs = (; kind = :raw_data, tasks = [
        raw(series = "01_setup", unit = REPS_120[j], traj = t, seed = 100 + 10*j + t, start = (1, q(4*j, 1)),
            sim_days = q(120, 4), sample_hours = q(48, 24), phase_shift = -1, fac_pert_T = 0.001f0, fac_pert_q = 0f0)
        for j in 1:3 for t in 1:5]),

    # Error growth curves
    error_growth = (; kind = :derive, tasks = [
        derive(series = "01_setup", unit = "error_growth_120days", steps = (:error_growth,),
               raw_units = REPS_120, trajs = 1:5),
    ]),

    # Training data: trajectories 1-3 training, 4 validation (n_val_trajs = 1), from training restarts
    train_data = (; kind = :raw_data, tasks = [
        raw(series = "02_offline", unit = "01_training_data", traj = t, seed = 1000 + t, data_type = :training,
            start = q(start, (start[1], 1)), t_spinup = q(Day(30), Day(1)),
            sim_days = q(365, 3), sample_hours = 24, phase_shift = -1, offset_hours = 6f0 * (t - 1))
        for (t, start) in enumerate([(2, 1), (3, 1), (2, 7), (3, 7)])]),

    # Column IO dataset, then the zscore statistics fitted on it (all 4 trajectories, validation included)
    column_io = (; kind = :derive, tasks = [
        derive(series = "02_offline", unit = "training_data", steps = (:column_io, :zscore),
               raw_unit = "01_training_data", trajs = 1:4),
    ]),

    # Weather reference: 2 trajectories from evaluation restarts, exactly 8-hourly (lead times match)
    weather_ref = (; kind = :raw_data, tasks = [
        raw(series = "03_reference", unit = "weather", traj = t, seed = 3000 + t, data_type = :evaluation,
            start = start, t_spinup = q(Day(30), Day(1)),
            sim_days = q(365 + 14 + 1, 3), sample_hours = 8f0, phase_shift = 0, offset_hours = 4f0 * (t - 1))
        for (t, start) in enumerate([(4, 1), (5, 1)])]),

    # Reference climate and climate noise floor (the target from the evaluation restarts)
    climate_ref = (; kind = :climate, tasks = [
        climate_ref(unit = "climate_ref"),
        climate_ref(unit = "climate_noise", fac_pert_T = 0.02f0),
    ]),
)


PLAN = setup_plan(; STEPS, RUN)
