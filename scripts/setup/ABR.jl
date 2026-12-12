### SETUP ABR (DRAFT - the CO2 design is still open: levels, unseen test levels, ramp)
###
### Everything the ABR experiments need, generated ONCE (switch the steps on in RUN). As setup/OBLW.jl, but
### for every CO2 level of ABR_CO2 (scripts/common.jl): 5 spinup runs per level, run = (level - 1) * 5 + k
###     spinup          5 spinup runs per CO2 level from the SW default state, 10 years     -> raw data 01_setup
###     restarts        restart states (run, season) of all runs                            -> data/restart_states/ABR/default/
###     spinup_stats    spinup drift + RMSE caps, per CO2 level                             -> results/ABR/spinup_<level>/
###     train_data      4 trajectories per CO2 level from its training restarts, 1 year     -> raw data 02_offline
###                         trajectories ordered so the LAST ones are one per level (n_val_trajs = number of levels)
###     column_io       column IO dataset + zscore statistics over all levels               -> data/column_io/ABR/, data/zscore/ABR/
###     weather_ref     weather reference per CO2 level: 2 trajectories, 8-hourly           -> raw data 03_reference
###     climate_ref     reference climate + noise floor per CO2 level (EVAL_ABR)           -> results/ABR/climate_ref_<level>, ...
###
### Run (every switched on step is one array job, each waits for the one before):
###     bash scripts/launch.sh setup ABR all
###     bash scripts/launch.sh setup ABR --list
###
### QUICK = true: a tiny version of every step (minutes), written to ABR_test instead of ABR.
### !!! A full run OVERWRITES the data of ABR !!!





# Tiny version of every step for testing (q(full, quick) picks the value)
QUICK  = false
q(full, quick) = QUICK ? quick : full

# Data folder name (data/*/<SCHEME>/, results/<SCHEME>/) and the target constants (CO2 set per level)
SCHEME = q("ABR", "ABR_test")
TARGET = TARGETS.ABR

# CO2 levels of the setup
LEVELS = collect(keys(ABR_CO2))


# Steps to run (in this order)
RUN = (;
    spinup       = false,       # 15 jobs, ~4 h each
    restarts     = false,       # 1 job,  minutes
    spinup_stats = false,       # 1 job per level, minutes
    train_data   = false,       # 12 jobs, ~30 min each
    column_io    = false,       # 1 job,  hours
    weather_ref  = false,       # 2 jobs per level, ~30 min each
    climate_ref  = false,       # 2 jobs per level, ~5 h each
)










### Defaults of the steps

# Defaults of a raw data trajectory and a derive task (scripts/common.jl), for this target
RAW    = (; SETUP_RAW..., scheme = SCHEME, TARGET...)
DERIVE = (; SETUP_DERIVE..., scheme = SCHEME, n_keep = q(13, 7), stride = q(4, 1), day_min = q(3*365, 0))

# Typo-safe task constructors
raw(; kw...)    = checked_merge(RAW, (; kw...))
derive(; kw...) = checked_merge(DERIVE, (; kw...))

# Season of a restart state (QUICK has only 7 seasons per run)
season(s) = q(s, min(s, 7))

# Reference climate runs of one level: its evaluation protocol, with the target at its CO2 as baseline
function climate_ref(level; kw...)
    eval_climate = q(EVAL_ABR(level).climate, merge(EVAL_ABR(level).climate, (;
        restart_scheme = SCHEME, restarts = [(abr_run(level, 4), 1)], n_years = 2, year_days = 2)))
    base = (; eval_climate..., TARGET..., co2 = ABR_CO2[level], scheme = SCHEME, unit = "", baseline = :ABR)
    return checked_merge(base, (; kw...))
end










### Steps (tasks numbered from 0 in this order)

STEPS = (;

    # Spinup runs from the SW default initial state, 5 per CO2 level (trajectory = run)
    spinup = (; kind = :raw_data, tasks = [
        raw(series = "01_setup", unit = "01_restart_states", traj = abr_run(level, k), seed = abr_run(level, k),
            co2 = ABR_CO2[level], sim_days = q(10*365, 8), sample_hours = q(7*24, 24), phase_shift = -1)
        for level in LEVELS for k in 1:ABR_N_RUNS]),

    # Restart states (run, season) of all spinup runs
    restarts = (; kind = :derive, tasks = [
        derive(series = "01_setup", unit = "restart_states", steps = (:restart_states,),
               raw_unit = "01_restart_states", trajs = 1:length(LEVELS)*ABR_N_RUNS),
    ]),

    # Spinup drift and RMSE caps between the runs of one level
    spinup_stats = (; kind = :derive, tasks = [
        derive(series = "01_setup", unit = "spinup_$(level)", steps = (:global_means, :rmse_caps),
               raw_unit = "01_restart_states", trajs = abr_run(level, 1):abr_run(level, ABR_N_RUNS))
        for level in LEVELS]),

    # Training data: 4 trajectories per level, numbered t = (j - 1) * n_levels + i (j = 4: one validation trajectory per level)
    train_data = (; kind = :raw_data, tasks = [
        raw(series = "02_offline", unit = "01_training_data", traj = t, seed = 1000 + t, data_type = :training,
            co2 = ABR_CO2[level], start = (abr_run(level, k), season(s)), t_spinup = q(Day(30), Day(1)),
            sim_days = q(365, 3), sample_hours = 24, phase_shift = -1, offset_hours = 6f0 * (j - 1))
        for (j, (k, s)) in enumerate([(2, 1), (3, 1), (2, 7), (3, 7)]) for (i, level) in enumerate(LEVELS)
        for t in ((j - 1) * length(LEVELS) + i,)]),

    # Column IO dataset, then the zscore statistics fitted on it (all levels, validation included)
    column_io = (; kind = :derive, tasks = [
        derive(series = "02_offline", unit = "training_data", steps = (:column_io, :zscore),
               raw_unit = "01_training_data", trajs = 1:4*length(LEVELS)),
    ]),

    # Weather reference per level: 2 trajectories from its evaluation restarts, exactly 8-hourly
    weather_ref = (; kind = :raw_data, tasks = [
        raw(series = "03_reference", unit = "weather_$(level)", traj = t, seed = 3000 + t, data_type = :evaluation,
            co2 = ABR_CO2[level], start = (abr_run(level, k), 1), t_spinup = q(Day(30), Day(1)),
            sim_days = q(365 + 14 + 1, 3), sample_hours = 8f0, phase_shift = 0, offset_hours = 4f0 * (t - 1))
        for level in LEVELS for (t, k) in enumerate((4, 5))]),

    # Reference climate and climate noise floor per level
    climate_ref = (; kind = :climate, tasks = [
        task for level in LEVELS for task in (
            climate_ref(level; unit = "climate_ref_$(level)"),
            climate_ref(level; unit = "climate_noise_$(level)", fac_pert_T = 0.02f0),
        )]),
)


PLAN = setup_plan(; STEPS, RUN)
