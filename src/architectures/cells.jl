### Recurrent cells
###
### Building and setpping forward different BiRNN architecture cells
###         - 1) Cell building
###         - 2) Vanilla cell
###         - 3) LSTM cell










### 1) Cell building

# Utility wrapper for building cells based on their name
build_cell(name::Symbol, n_feat, width, act) = build_cell(Val(name), n_feat, width, act)

# Fallback for unknown cells
build_cell(v::Val, n_feat, width, act) = error("Unknown recurrent cell: $(typeof(v).parameters[1])")


# Build a vanilla cell
build_cell(::Val{:vanilla}, n_feat, width, act) = VanillaCell(Lux.Dense(n_feat + width => width, act))

# Build a LSTM cell
build_cell(::Val{:lstm}, n_feat, width, act) = LSTMCell(Lux.Dense(n_feat + width => 4*width))










### 1) Vanilla cell

# Vanilla BiRNN cell for multiple dispatch
#   - h_new = act(W * [x; h] + n)
#   - carry state is hidden state h
struct VanillaCell{D} <: Lux.AbstractLuxWrapperLayer{:dense}
    dense::D                    # Dense(n_feat + width => width, act)
end



# Number of state vectors carried between interfaces
#   - vanilla BiRNN: only h
n_state(::VanillaCell) = 1

# Build carry from surface encoder output
#   - already has the right form
init_carry(::VanillaCell, v, width) = v

# Extracting flux state h out of carry
readout(::VanillaCell, carry) = carry



# One recurrent update: layer features (x) + previous state (h) -> new state h'
@inline step_cell(cell::VanillaCell, x, carry, ps, st) = first(cell.dense(vcat(x, carry), ps, st))










### 3) LSTM cell

# Sigmoid via the exact identity σ(x) = (1 + tanh(x/2)) / 2, with NNlib's rational tanh_fast
#   - NNlib.sigmoid_fast uses exp and does not vectorize; this one does (gate loop ~8x faster, measured 10-18)
#   - max abs error vs the exact sigmoid 1.8e-7 (Float32 precision)
@inline sigmoid_tanh(x) = 0.5f0 + 0.5f0 * Lux.NNlib.tanh_fast(0.5f0 * x)


# LSTM BiRNN cell
#   - carry state is hidden state h and memory c, stacked into ONE array [h; c] (stored like the vanilla carry)
#   - step_cell must NOT be inlined: inlined into the sweep loop, Enzyme returns exactly zero gradients for the
#     cell parameters (measured 10-06, tests/test_birnn_gradient.jl; @noinline matches finite differences)
struct LSTMCell{D} <: Lux.AbstractLuxWrapperLayer{:dense}
    dense::D                    # Dense(n_feat + width => width, act)
end



# Number of state vectors carried between interfaces
#   - LSTM: h and c
n_state(::LSTMCell) = 2

# Build carry from surface encoder output
#   - already has the right form [h; c]
init_carry(::LSTMCell, v, width) = v

# Hidden state h and memory c out of the stacked carry [h; c]
split_carry(carry::AbstractVector) = (w = size(carry, 1) ÷ 2; (carry[1:w], carry[w+1:2w]))
split_carry(carry::AbstractMatrix) = (w = size(carry, 1) ÷ 2; (carry[1:w, :], carry[w+1:2w, :]))

# Extracting flux state h out of carry
readout(::LSTMCell, carry) = first(split_carry(carry))



# j-th block of width w out of the stacked gate vector (online) or matrix (offline)
#       - e.g. j = 3 leads to "candidate" gate
@inline gate_block(z::AbstractVector, j, w) = z[(j-1)*w+1 : j*w]
@inline gate_block(z::AbstractMatrix, j, w) = z[(j-1)*w+1 : j*w, :]



# One recurrent update: layer features (x) + previous carry (h, c) -> new carry (h', c')
#   - online: x ... Vector
#   - @noinline: see the header of this section (inlined -> zero Enzyme gradients)
@noinline function step_cell(cell::LSTMCell, x::AbstractVector, carry, ps, st)

    # Unpack the carry and read the state width
    h, c = split_carry(carry)
    w = size(h, 1)

    # Gates: sigmoid for the three fractions, tanh for the signed candidate
    z = first(cell.dense(vcat(x, h), ps, st))
    i = Lux.sigmoid.(gate_block(z, 1, w))       # input:     how much of the candidate is written
    f = Lux.sigmoid.(gate_block(z, 2, w))       # forget:    how much of the memory survives (transmissivity)
    g = tanh.(       gate_block(z, 3, w))       # candidate: candidate contribution (emission)
    o = Lux.sigmoid.(gate_block(z, 4, w))       # output:    how much of the memory is exposed as h

    # Calculate new carries
    c_new = [f[k] * c[k] + i[k] * g[k] for k in 1:w]
    h_new = [o[k] * tanh(c_new[k])     for k in 1:w]

    return vcat(h_new, c_new)
end

#   - offline + batched inference: x ... Matrix
#   - fused: one loop over all gates, no temporary arrays (~2x faster than the broadcast form, measured 10-10)
#   - same formula as the vector method, only sigmoid_tanh/tanh_fast (difference ~5e-7)
@noinline function step_cell(cell::LSTMCell, x::AbstractMatrix, carry, ps, st)

    # Read the state width and the hidden state h
    #   - a copy, NOT a view: Enzyme fails on vcat(Matrix, SubArray) (IllegalTypeAnalysisException, 10-10)
    w = size(carry, 1) ÷ 2
    h = carry[1:w, :]

    # Stacked gates of all columns: [input; forget; candidate; output]
    z = first(cell.dense(vcat(x, h), ps, st))

    # New carry [h'; c'], filled element by element
    carry_new = similar(carry)

    #   - @inbounds + @simd: the elements are independent, so the inner loop is vectorized
    #     (without them the bounds checks block SIMD and this loop took ~2/3 of the network time, measured 10-18)
    @inbounds for j in axes(z, 2)
        @simd for k in 1:w
            i = sigmoid_tanh(z[k, j])                    # input:     how much of the candidate is written
            f = sigmoid_tanh(z[w+k, j])                  # forget:    how much of the memory survives (transmissivity)
            g = Lux.NNlib.tanh_fast(   z[2w+k, j])       # candidate: candidate contribution (emission)
            o = sigmoid_tanh(z[3w+k, j])                 # output:    how much of the memory is exposed as h

            c_new = f * carry[w+k, j] + i * g
            carry_new[w+k, j] = c_new
            carry_new[k, j]   = o * Lux.NNlib.tanh_fast(c_new)
        end
    end

    return carry_new
end