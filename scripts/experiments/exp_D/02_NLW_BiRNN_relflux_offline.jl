### EXPERIMENT D - 02: NeuralLW BiRNN OFFLINE with RelFluxOutput (cell and width sweep, as D 01)
###
### Questions:
###     - Does predicting the net fluxes relative to the surface emission (F_k / slwu, per-interface z-score)
###       fix the SLWD/OLW weakness of the BiRNN in D 01?
###       (offline test 10-19: LSTM W64 val loss -30 %, robust over 2 seeds; does NOT help the flux MLP of exp_C)
###
### Sweep: (2 x 3), identical to 01_NLW_BiRNN_offline except output_form = RelFluxOutput()
###     - Cell:         vanilla (:RNN), LSTM (:LSTM)
###     - Width:        16, 32, 64 (hidden state carried between the layers)
###
### Baselines (not trained, built from a recipe), and where they are generated:
###     - OBLW          the target       weather: b_OBLW here (sanity check, RMSE exactly 0), timing reference here
###                                      climate: results/OBLW/climate_ref     (targets/OBLW/03_reference.jl)
###     - OBLW pert.    climate noise    climate: results/OBLW/climate_noise   (targets/OBLW/03_reference.jl)
###
### Stages, in this order:
###     1) training     bash scripts/launch.sh training exp_D 02_NLW_BiRNN_relflux_offline
###     2) rollout      bash scripts/launch.sh rollout  exp_D 02_NLW_BiRNN_relflux_offline 0-6          weather (b_OBLW, all units)
###                     climate only for a shortlist: climate of unit i (0-based in UNITS) is task 7+i
###     3) timing       bash scripts/launch.sh timing   exp_D 02_NLW_BiRNN_relflux_offline





# Define series name
SERIES_NAME = "02_NLW_BiRNN_relflux_offline"


# Stack the default blocks of every stage
DEFAULTS = (;
    training = merge(train_base(), train_oblw(), train_offline(), train_neurallw()),
    rollout  = merge(roll_base(),  roll_oblw(),  roll_weather(),  roll_climate()),
    timing   = merge(time_base(),  time_oblw()),
)


# Recurrent cells of the sweep, unit name -> arch type
CELLS = (; rnn = :RNN, lstm = :LSTM)

# Width axis
WIDTHS = (16, 32, 64)           # width of the hidden state


# Trained units
UNITS = [

    (;
        unit        = "$(cell)_w$(lpad(width, 3, '0'))",
        output_form = RelFluxOutput(),

        arch_type   = CELLS[cell],
        width       = width,
        act         = tanh,

        eta0        = 1f-2,     # same schedule as the MLPs of exp_B/exp_C (1f-2, decay 0.9, 60 epochs)

        n_epochs    = 60
    )

    for cell in keys(CELLS) for width in WIDTHS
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
