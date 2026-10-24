### EXPERIMENT C - 01: NeuralLW MLP FLUX OUTPUT OFFLINE (architecture sweep)
###
### Questions:
###     - Does the energy conserving FluxOutput remove the TOA imbalance bias of exp_B?
###     - How does it compare to Direct, Linear and Planck at the same architecture?
###
### Sweep: (3 x 2)
###     - Width:        32, 64, 128
###     - Depth:        1, 2 (the depths of the exp_B shortlist, H3 never paid off there)
###
### Baselines (not trained, built from a recipe), and where they are generated:
###     - OBLW          the target       weather: b_OBLW here (sanity check, RMSE exactly 0), timing reference here
###                                      climate: results/OBLW/climate_ref     (targets/OBLW/03_reference.jl)
###     - OBLW pert.    climate noise    climate: results/OBLW/climate_noise   (targets/OBLW/03_reference.jl)
###
### Stages, in this order:
###     1) training     bash scripts/launch.sh training exp_C 01_NLW_MLP_flux_offline
###     2) rollout      bash scripts/launch.sh rollout  exp_C 01_NLW_MLP_flux_offline 0-6          weather (b_OBLW, all units)
###                     bash scripts/launch.sh rollout  exp_C 01_NLW_MLP_flux_offline 9,10         climate (W64 H1, W64 H2)
###                         climate of unit i (0-based in UNITS) is task 7+i
###     3) timing       bash scripts/launch.sh timing   exp_C 01_NLW_MLP_flux_offline





# Define series name
SERIES_NAME = "01_NLW_MLP_flux_offline"


# Stack the default blocks of every stage
DEFAULTS = (;
    training = merge(train_base(), train_oblw(), train_offline(), train_neurallw()),
    rollout  = merge(roll_base(),  roll_oblw(),  roll_weather(),  roll_climate()),
    timing   = merge(time_base(),  time_oblw()),
)


# Architecture axes
WIDTHS = (32, 64, 128)          # width of the hidden layers
DEPTHS = (1, 2)                 # number of hidden layers


# Trained units
UNITS = [

    (;
        unit        = "flux_w$(lpad(width, 3, '0'))_h$(depth)",
        output_form = FluxOutput(),

        arch_type   = :MLP,
        width       = width,
        n_hidden    = depth,
        act         = tanh,

        eta0        = 1f-2,

        n_epochs    = 60
    )

    for width in WIDTHS for depth in DEPTHS
]

# Baselines
OBLW = (; unit = "b_OBLW", baseline = :OBLW)


# Define the tasks of every stage
#   - rollout: b_OBLW weather only, its climate is the reference results/OBLW/climate_ref
#   - timing:  the first task is the reference every runtime is relative to
SERIES = (;
    training = UNITS,
    rollout  = split_tasks(DEFAULTS.rollout, [weather_only(OBLW); names_only(UNITS)]),
    timing   = [OBLW; names_only(UNITS)],
)
