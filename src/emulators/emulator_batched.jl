### BatchedLW wrapper
###
### Runs the network of a NeuralLW ONCE per timestep on all grid columns (inference only: rollout + timing)
###     - 1) General Definition
###     - 2) SpeedyWeather Interface
###
### SpeedyWeather calls per timestep first the global hook parameterization!(vars, scheme, model) of every
### parameterization, then the column hook parameterization!(ij, vars, scheme, model) for every column:
###     - global hook:  gather the inputs of all columns -> one forward pass on the (n_in, npoints) matrix
###     - column hook:  write tendencies/fluxes of column ij from the stored output matrix (unchanged write_lw!)
###
### Training is NOT wrapped: online stays per column (verified Enzyme path), offline is already batched.
### Calling the column hook without the global hook of the same step reads the outputs of the previous step!










### 1) General Definition

# Batched wrapper around a NeuralLW emulator
struct BatchedLW{E,M} <: AbstractEmulatorLW
    emulator::E             # wrapped NeuralLW
    X::M                    # inputs  (n_in,  npoints)
    Y::M                    # outputs (n_out, npoints), only valid within the current step
end


# Constructor allocating the input and output matrices for the whole grid
function BatchedLW(em::NeuralLW, spectral_grid::SpectralGrid)

    # Input and output dimension, number of grid columns
    n_in    = length(em.zscore.input_mean)
    n_out   = length(em.zscore.output_mean)
    npoints = spectral_grid.npoints

    return BatchedLW(em, zeros(Float32, n_in, npoints), zeros(Float32, n_out, npoints))
end










### 2) SpeedyWeather Interface

# Initializing function for SpeedyWeather (initializes the wrapped emulator)
function SpeedyWeather.initialize!(b::BatchedLW, model::PrimitiveEquation)

    # The matrices must match the grid of the model
    size(b.X, 2) == model.spectral_grid.npoints ||
        error("BatchedLW built for $(size(b.X, 2)) grid points, model has $(model.spectral_grid.npoints)!")

    return SpeedyWeather.initialize!(b.emulator, model)
end


# Global hook (once per step, before the column loop): one forward pass for all columns
function SpeedyWeather.parameterization!(
    vars::SpeedyWeather.Variables,
    b::BatchedLW,
    model::SpeedyWeather.AbstractModel,
)

    # Shortcut variables
    (; emulator, X, Y) = b

    # Gather the inputs of every column
    for ij in axes(X, 2)
        fill_inputs!(view(X, :, ij), emulator.input_spec, ij, vars, model, emulator)
    end


    # Normalize input variables
    X .= zscore.(X, emulator.zscore.input_mean, emulator.zscore.input_std)

    # Lux forward pass on all columns at once
    Y_norm, _ = Lux.apply(emulator.nn, X, emulator.ps, emulator.st)

    # Renormalize output variables
    Y .= inv_zscore.(Y_norm, emulator.zscore.output_mean, emulator.zscore.output_std)

    return nothing
end


# Column hook: write tendencies and fluxes of column ij from the stored outputs
Base.@propagate_inbounds function SpeedyWeather.parameterization!(
    ij,
    vars::SpeedyWeather.Variables,
    b::BatchedLW,
    model::SpeedyWeather.AbstractModel,
)

    write_lw!(ij, vars, model, b.emulator; Y = view(b.Y, :, ij))

    return nothing
end


# Info of the wrapped emulator (rollout info files), marked as batched
info_scheme(b::BatchedLW) = (; info_scheme(b.emulator)..., batched = true)


# SpeedyWeather >= 0.23 bundles shortwave + longwave into one Radiation component, which forwards only the COLUMN
# hooks. Its global hook falls back to SW's no-op, so the BatchedLW forward pass would never run.
# Forward the global hooks of both streams for a Radiation that holds a BatchedLW (only our type, no piracy).
function SpeedyWeather.parameterization!(
    vars::SpeedyWeather.Variables,
    radiation::SpeedyWeather.Radiation{<:Any, <:BatchedLW},
    model::SpeedyWeather.AbstractModel,
)
    SpeedyWeather.parameterization!(vars, radiation.shortwave, model)
    SpeedyWeather.parameterization!(vars, radiation.longwave, model)
    return nothing
end
