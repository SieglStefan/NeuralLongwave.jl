### Restart States
###
### SpeedyWeather OBLW equilibrium states used for restarting simulations
###
### A restart state is (run, season), derived by scripts/targets/<SCHEME>/01_setup.jl:
###     - run       one of the 7 independent 10-year spinup runs (1-7)
###     - season    one of 13 states from the last year of that run, 4 weeks apart (1-13)
###
### The split is by run, so no evaluation ever starts from the climate a training run saw:
###     - run  1        setup studies (error growth / doubling time in 01_setup)
###     - runs 2-3      training   (offline training data, online training)
###     - runs 4-7      evaluation (weather reference, climate rollouts, timing)
###
### Every other file picks its restart states from these lists





# Training: all seasons of runs 2-3
TRAIN_RESTARTS = [(run, season) for season in 1:13 for run in 2:3]

# Evaluation: every second season of runs 4-7
EVAL_RESTARTS  = [(run, season) for season in 1:2:11 for run in 4:7]

# Validation of online training: three seasons of run 1 (neither trained on nor evaluated)
VAL_RESTARTS   = [(1, season) for season in (1, 5, 9)]
