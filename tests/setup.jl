### Shared test setup
###
### Packages, constants and helpers used by every test file
###         - 1) Packages and constants
###         - 2) Scheme and simulation helpers
###         - 3) Comparison helpers
###
### Every test file starts with   @isdefined(SG) || include("setup.jl")
### so it runs on its own (julia --project=. tests/test_xxx.jl) and inside runtests.jl.










### 1) Packages and constants

using NeuralLongwave
using SpeedyWeather
using Lux
using Enzyme
using Optimisers
using Accessors
using Random
using LinearAlgebra
using Statistics
using Dates
using Test

# Short module name for the non-exported functions
const NL = NeuralLongwave


# Spectral grid of every test (the same as the experiment files in scripts/experiments/)
const SG = SpectralGrid(truncation = 32, nlayers = 8)
const NLAYERS = SG.nlayers

# Stored data used by the tests (must exist locally, see memory: hpc-workflow)
#   - DATA = "OBLW":       the production data (data/*/OBLW/)
#   - DATA = "OBLW_test":  the QUICK data of scripts/setup/OBLW.jl (minutes to generate, until OBLW is regenerated on SW 0.23)
const DATA        = "OBLW_test"
const ZSCORE      = (; zscore_scheme = DATA, zscore_unit = "default")           # data/zscore/<DATA>/default
const RESTART     = (; scheme = DATA, unit = "default")                         # data/restart_states/<DATA>/default
const TARGET_DATA = (; scheme = DATA, unit = "training_data")                   # data/column_io/<DATA>/training_data

# Radiation constants of target and emulator (OBLW)
const RAD = (; em_ocean = 0.98f0, em_land = 0.98f0, co2 = 280f0)

# Emulator inputs (OBLW)
const INPUT_NAMES = [:T, :sinlat2, :ps, :Usfc]


# Output forms by name
const OUTPUT_FORMS = (; direct = DirectOutput(), linear = LinearOutput(), planck = PlanckOutput(), flux = FluxOutput(), relflux = RelFluxOutput())

# Architecture types of build_scheme by emulator name
const ARCH_TYPES = (; mlp = :MLP, birnn = :RNN, lstm = :LSTM)

# (emulator, output form) pairs tested offline and in-sim (the RNNs support FluxOutput / RelFluxOutput only)
const EMULATOR_CONFIGS = [
    (:const, :planck),
    (:mlp,   :direct),
    (:mlp,   :linear),
    (:mlp,   :planck),
    (:mlp,   :flux),
    (:birnn, :flux),
    (:lstm,  :flux),
    (:lstm,  :relflux),
]










### 2) Scheme and simulation helpers

# OneBandLongwave target scheme
oblw() = build_scheme(:OBLW, SG; RAD...)


# Emulator by name (:const, :mlp, :birnn, :lstm) and output form name (:direct, :linear, :planck, :flux)
function test_emulator(emulator::Symbol, output_form::Symbol; width = 8, seed = 1)

    # Seed the parameter initialization (build_scheme uses the default RNG)
    Random.seed!(seed)

    # ConstLW has no network
    if emulator === :const
        return build_scheme(:ConstLW, SG; output_form = OUTPUT_FORMS[output_form], ZSCORE..., RAD...)
    end

    return build_scheme(:NeuralLW, SG;
        arch_type   = ARCH_TYPES[emulator],
        n_hidden    = 1,
        width       = width,
        act         = tanh,
        inputs      = INPUT_NAMES,
        output_form = OUTPUT_FORMS[output_form],
        ZSCORE..., RAD...,
    )
end


# Fresh (initialized) simulation with a given longwave scheme
new_sim(scheme) = initialize!(PrimitiveWetModel(SG; radiation = Radiation(SG; longwave = scheme)))

# Restart state (run, season) of the test restart data
restart(run = 1, season = 1) = NL.restart_state(RESTART.scheme, RESTART.unit, run, season)


# Simulation ready for manual stepping, restarted from a stored restart state (the pattern of rollout_weather)
function restarted_sim(scheme; run = 1, season = 1, total_steps = 100)

    sim = new_sim(scheme)
    NL.spinup_leapfrog!(sim; total_steps)
    NL.restart_from!(sim, restart(run, season), 0)

    return sim
end


# Generate a small raw data trajectory (OBLW, restart state (1,1), 1 state per day) into dir
function make_raw_data(dir; traj = 1, sim_days = 3)

    NL.generate_raw_data(;
        traj,
        start          = (1, 1),
        data_type      = :test,
        dir,
        seed           = traj,
        spectral_grid  = SG,
        model_type     = PrimitiveWetModel,
        lw_scheme      = oblw(),
        co2            = nothing,                       # OBLW: no greenhouse gases
        t_spinup       = Day(1),
        start_date     = DateTime(2000, 1, 1),          # unused for a restart start
        restart_scheme = RESTART.scheme,
        restart_unit   = RESTART.unit,
        sample_hours   = 24,
        phase_shift    = 0,
        sim_days,
        offset_hours   = 0,
        fac_pert_T     = 1f0,
        fac_pert_q     = 0.1f0,
    )

    return dir
end










### 3) Comparison helpers

# Plain array of a field, spectral array or view
plain(x) = Array(x)

# Largest absolute difference of two arrays (NaN entries, e.g. SST over land, are skipped)
maxabs(a, b) = maximum(d -> isnan(d) ? 0f0 : abs(d), plain(a) .- plain(b))

# Bit-exact equality of two arrays (NaN == NaN, e.g. SST over land)
bitequal(a, b) = isequal(plain(a), plain(b))

# Relative error of a against b (whole array)
relerr(a, b) = sqrt(sum(abs2, plain(a) .- plain(b)) / sum(abs2, plain(b)))


# All prognostic state fields of a simulation that must survive restarts, as plain arrays
state_fields(vars) = (;
    vorticity     = plain(vars.prognostic.vorticity),
    divergence    = plain(vars.prognostic.divergence),
    temperature   = plain(vars.prognostic.temperature),
    humidity      = plain(vars.prognostic.humidity),
    pressure      = plain(vars.prognostic.pressure),
    grid_T        = plain(vars.grid.temperature),
    sst           = plain(vars.prognostic.ocean.sea_surface_temperature),
    soil_T        = plain(vars.prognostic.land.soil_temperature),
    soil_moisture = plain(vars.prognostic.land.soil_moisture),
    olw           = plain(vars.parameterizations.outgoing_longwave),
)
