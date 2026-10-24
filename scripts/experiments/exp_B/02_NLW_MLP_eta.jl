### EXPERIMENT B - 02: NeuralLW MLP ONLINE LEARNING RATE SEARCH (fine tuning of an offline MLP)
###
### Questions:
###     - Which learning rate does online training of a warm-started offline MLP tolerate
###       (parallel starts, warm-up, n_seg curriculum, parameter average, validation)?
###     - Readout: validation_online.csv relative to update 0 and to the frozen control (eta0 = 0), disp in training.csv
###
### Sweep: (1 x 4)
###     - Planck, width 64, depth 2, warm started from 01_NLW_MLP_offline
###     - eta0:         0 (frozen control), 5e-4, 1e-3, 5e-3
###
### No rollouts: the chosen learning rate is rolled out with three seeds in 03_NLW_MLP_online
###
### Stages, in this order:
###     1) training     one job, the units share one Enzyme compilation (scripts/run_many.jl, UNITS = 0:3)





# Define series name
SERIES_NAME = "02_NLW_MLP_eta"


# Stack the default blocks of every stage
DEFAULTS = (;
    training = merge(train_base(), train_oblw(), train_online(), train_neurallw()),
)


# Swept learning rates, unit name suffix -> eta0
ETAS = (; eta0 = 0f0, eta5e4 = 5f-4, eta1e3 = 1f-3, eta5e3 = 5f-3)


# Trained units
UNITS = [

    (;
        unit            = "planck_w064_h2_$(eta)",
        output_form     = PlanckOutput(),

        arch_type       = :MLP,
        width           = 64,
        n_hidden        = 2,
        act             = tanh,

        init_experiment = "exp_B",
        init_series     = "01_NLW_MLP_offline",
        init_unit       = "planck_w064_h2",

        eta0            = ETAS[eta],

        n_updates       = 50,       # reaches n_seg_max = 30 at update 41
        n_accum         = 1,        # 10 segments per update (half of the production setting)
    )

    for eta in keys(ETAS)
]


# Define the tasks of every stage
SERIES = (;
    training = UNITS,
)
