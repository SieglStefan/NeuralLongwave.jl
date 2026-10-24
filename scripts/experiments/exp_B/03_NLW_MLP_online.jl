### EXPERIMENT B - 03: NeuralLW MLP FULL ONLINE (best learning rate of 02_NLW_MLP_eta, three seeds)
###
### Questions:
###     - Does online training improve a warm-started offline MLP?
###     - Rollout compared pairwise to its offline parent (01_NLW_MLP_offline/planck_w064_h2)
###     - Is the result robust against the training seed?
###
### Sweep: 3 seeds
###     - Planck, width 64, depth 2, warm started from 01_NLW_MLP_offline
###     - eta0 = 5e-4 (02_NLW_MLP_eta), seeds 5000-5002
###     - capped segment: n_seg_max = 20 (curriculum 10, 15, 20, 20, 20), the gradient explodes beyond 20 steps
###       (control gnorm 3x at 25, 25x at 30), production setting n_accum = 2 (20 segments per update)
###
### Baselines: none here, the offline parent's weather and climate rollouts are in 01_NLW_MLP_offline,
### the reference climate and noise floor in results/OBLW/ (targets/OBLW/03_reference.jl)
###
### Stages, in this order:
###     1) training     one job, the units share one Enzyme compilation (scripts/run_many.jl, UNITS = 0:2)
###     2) rollout      bash scripts/launch.sh rollout exp_B 03_NLW_MLP_online
###                         weather: tasks 0-2 (seeds 5000-5002), climate: tasks 3-5 (seeds 5000-5002)





# Define series name
SERIES_NAME = "03_NLW_MLP_online"


# Stack the default blocks of every stage
DEFAULTS = (;
    training = merge(train_base(), train_oblw(), train_online(), train_neurallw()),
    rollout  = merge(roll_base(),  roll_oblw(),  roll_weather(),  roll_climate()),
)


# Trained units: one per seed
UNITS = [

    (;
        unit            = "planck_w064_h2_eta5e4_seg20_s$(k)",
        output_form     = PlanckOutput(),

        arch_type       = :MLP,
        width           = 64,
        n_hidden        = 2,
        act             = tanh,

        init_experiment = "exp_B",
        init_series     = "01_NLW_MLP_offline",
        init_unit       = "planck_w064_h2",

        seed            = 5000 + k - 1,
        eta0            = 5f-4,

        n_updates       = 50,
        n_seg_max       = 20,       # capped segment (see header)
        n_accum         = 2,        # 20 segments per update (production setting)
    )

    for k in 1:3
]


# Define the tasks of every stage
SERIES = (;
    training = UNITS,
    rollout  = split_tasks(DEFAULTS.rollout, names_only(UNITS)),
)
